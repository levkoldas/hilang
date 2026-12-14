// Package proof implements the proof-engineering passes of §31.3 over the
// module's own proof artifacts: its theorems (theorem, lemma and law
// declarations with their kernel-checked proofs), its obligations and the
// certificates that discharge them. Everything a pass decides goes
// through the proof kernel (core.Prover): proof states are the kernel's
// statements and hypotheses, a searched or proposed tactic script counts
// only when the kernel checks the proof it produces, and a recorded proof
// or certificate is replayed, never trusted.
//
// Agents attach their proof-search context to a theorem as attributes in
// HILANG's tactic syntax: `@[propose("induction xs; simp")]` is a proposed
// script (tactic-policy-verify admits it only when the kernel accepts it)
// and `@[failed("cases xs; omega")]` an attempt known to fail
// (failed-attempt-reuse records its diagnostic, the search avoids it).
package proof

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the proof passes.
const DiagCode = "domain-proof"

// Theorem is one theorem of the module with what its proof rests on.
type Theorem struct {
	Decl      *core.Decl
	Statement string   // the kernel's canonical goal
	Hyps      []string // the hypotheses of its context
	Local     bool     // declared by the module (not imported)
	// TypeDeps are the declarations the statement mentions; ProofDeps
	// the laws, theorems and functions its proof cites (rewrites and
	// unfoldings); Certificates the arithmetic certificates inside it.
	TypeDeps     []string
	ProofDeps    []string
	Certificates []string
	Proposed     []Script // @[propose] scripts
	Failed       []Script // @[failed] attempts
}

// Script is a tactic script and where it was written.
type Script struct {
	Text    string
	Tactics []core.Tactic
}

// Library is the module's proof artifacts.
type Library struct {
	Module   string
	Data     *core.ModuleData
	Theorems []Theorem
	prover   *core.Prover
}

// Extract reads the module's theorems; ok is false when the module has
// neither theorems nor obligations.
func Extract(v *domains.View) (*Library, bool, error) {
	lib := &Library{Module: v.Module, Data: v.Data}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if (d.Kind != "theorem" && d.Kind != "lemma" && d.Kind != "law") || d.Proof == nil {
			continue
		}
		t := Theorem{Decl: d, Local: !strings.Contains(d.Name, "::")}
		t.TypeDeps = globals(v, d)
		proofDeps(d.Proof, &t)
		for _, a := range d.Attributes {
			name := domains.AttributeName(a)
			if name != "propose" && name != "failed" {
				continue
			}
			s, err := script(a, d.Span)
			if err != nil {
				return nil, true, err
			}
			if name == "propose" {
				t.Proposed = append(t.Proposed, s)
			} else {
				t.Failed = append(t.Failed, s)
			}
		}
		lib.Theorems = append(lib.Theorems, t)
	}
	if len(lib.Theorems) == 0 && len(v.Data.Obligations) == 0 {
		return nil, false, nil
	}
	lib.prover = core.NewProver(v.Data)
	for i := range lib.Theorems {
		t := &lib.Theorems[i]
		goal, hyps, ok, err := lib.prover.Statement(t.Decl.Name)
		if err != nil {
			return nil, true, err
		}
		if ok {
			t.Statement, t.Hyps = goal, hyps
		} else {
			t.Statement = t.Decl.Result.String()
		}
	}
	return lib, true, nil
}

// Prover is the kernel over the library's module.
func (l *Library) Prover() *core.Prover { return l.prover }

// script parses the string argument of a propose or failed attribute: a
// tactic script in HILANG's syntax, tactics separated by semicolons.
func script(attr string, at ir.Span) (Script, error) {
	args := domains.AttributeArgs(attr)
	if len(args) != 1 {
		return Script{}, domains.Diagnostic(DiagCode, at, "@[%s] takes one tactic script, a string", domains.AttributeName(attr))
	}
	// CORE records a string argument by its contents.
	text := args[0]
	if unq, err := strconv.Unquote(text); err == nil {
		text = unq
	}
	s, err := ParseScript(text)
	if err != nil {
		return Script{}, domains.Diagnostic(DiagCode, at, "@[%s(%q)]: %v", domains.AttributeName(attr), text, err)
	}
	return s, nil
}

// ParseScript reads a tactic script: tactics separated by semicolons, each
// a tactic name and its name or number arguments.
func ParseScript(text string) (Script, error) {
	s := Script{Text: text}
	for part := range strings.SplitSeq(text, ";") {
		fs := strings.Fields(part)
		if len(fs) == 0 {
			continue
		}
		s.Tactics = append(s.Tactics, core.Tactic{Name: fs[0], Args: fs[1:]})
	}
	if len(s.Tactics) == 0 {
		return s, fmt.Errorf("empty tactic script")
	}
	return s, nil
}

// String renders a script canonically.
func (s Script) String() string { return render(s.Tactics) }

func render(ts []core.Tactic) string {
	parts := make([]string, len(ts))
	for i, t := range ts {
		parts[i] = strings.Join(append([]string{t.Name}, t.Args...), " ")
	}
	return strings.Join(parts, "; ")
}

// globals are the declarations of the module a theorem's statement and
// parameters mention, sorted.
func globals(v *domains.View, d *core.Decl) []string {
	seen := map[string]bool{}
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil {
			return
		}
		if t.Kind == core.KVar && t.Name != d.Name && v.Decl(t.Name) != nil {
			seen[t.Name] = true
		}
		for _, a := range t.Args {
			walk(a)
		}
		for _, b := range t.Binds {
			if b != nil {
				walk(b.Type)
			}
		}
	}
	walk(d.Result)
	for _, p := range d.Params {
		walk(p.Type)
	}
	for _, f := range formulaAtoms(d.Result) {
		if v.Decl(f) != nil {
			seen[f] = true
		}
	}
	out := make([]string, 0, len(seen))
	for n := range seen {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// formulaAtoms are the function names applied in a refinement statement
// (`double(n) = 2*n` mentions double).
func formulaAtoms(t *core.Term) []string {
	var out []string
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil {
			return
		}
		if t.Formula != nil {
			out = append(out, appliedNames(t.Formula.String())...)
		}
		for _, a := range t.Args {
			walk(a)
		}
	}
	walk(t)
	return out
}

// appliedNames are the names directly followed by an argument list in a
// kernel formula's text.
func appliedNames(s string) []string {
	var out []string
	rs := []rune(s)
	for i := 0; i < len(rs); i++ {
		if !isIdent(rs[i]) {
			continue
		}
		j := i
		for j < len(rs) && (isIdent(rs[j]) || rs[j] == ':' && j+1 < len(rs) && rs[j+1] == ':' || rs[j] == ':' && j > 0 && rs[j-1] == ':') {
			j++
		}
		if j < len(rs) && rs[j] == '(' {
			out = append(out, string(rs[i:j]))
		}
		i = j
	}
	return out
}

func isIdent(r rune) bool {
	return r == '_' || r == '\'' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9'
}

// proofDeps collects what a proof cites: rewrite steps name the law,
// theorem or function they apply, smt leaves carry certificates.
func proofDeps(p *core.Proof, t *Theorem) {
	if p == nil {
		return
	}
	if p.Kind == core.PRewrite && p.Formula != "" && (p.Tactic == "unfold" || p.Tactic == "law") {
		if !slices.Contains(t.ProofDeps, p.Formula) {
			t.ProofDeps = append(t.ProofDeps, p.Formula)
		}
	}
	if p.Kind == core.PSMT && p.Cert != nil {
		t.Certificates = append(t.Certificates, p.Cert.Hash().String())
	}
	for _, a := range p.Args {
		proofDeps(a, t)
	}
	sort.Strings(t.ProofDeps)
}

// RenderProof is a canonical rendering of a proof tree: rule, goal, cited
// formula or certificate, and the subproofs.
func RenderProof(p *core.Proof) string {
	var b strings.Builder
	var walk func(p *core.Proof)
	walk = func(p *core.Proof) {
		b.WriteString(p.Kind.String())
		if p.Tactic != "" {
			b.WriteString(" " + p.Tactic)
		}
		if p.Formula != "" {
			b.WriteString(" [" + p.Formula + "]")
		}
		if p.Cert != nil {
			b.WriteString(" #" + p.Cert.Hash().String()[:16])
		}
		if len(p.Args) > 0 {
			b.WriteString(" (")
			for i, a := range p.Args {
				if i > 0 {
					b.WriteString(", ")
				}
				walk(a)
			}
			b.WriteString(")")
		}
	}
	if p != nil {
		walk(p)
	}
	return b.String()
}

// ProofSize counts the nodes of a proof tree.
func ProofSize(p *core.Proof) int {
	if p == nil {
		return 0
	}
	n := 1
	for _, a := range p.Args {
		n += ProofSize(a)
	}
	return n
}

// Atom is a content-addressed declaration artifact (§31.2): the
// statement, the kernel-checked proof, its dependencies (type and proof
// dependencies apart), its certificates, its trust status, and the
// digest of the environment it was checked in.
type Atom struct {
	Name         string   `json:"name"`
	Kind         string   `json:"kind"`
	Statement    string   `json:"statement"`
	Hypotheses   []string `json:"hypotheses"`
	Proof        string   `json:"proof"`
	TypeDeps     []string `json:"type_deps"`
	ProofDeps    []string `json:"proof_deps"`
	Certificates []string `json:"certificates"`
	Status       string   `json:"status"`
	Env          string   `json:"env"`
	Hash         string   `json:"hash"`
}

// Atoms builds the atom of every local theorem. The environment digest is
// the content address of the module's declarations the theorem depends
// on, so an atom changes exactly when what it was checked against does.
func (l *Library) Atoms() ([]Atom, error) {
	taint, err := l.Taint()
	if err != nil {
		return nil, err
	}
	var out []Atom
	for _, t := range l.Theorems {
		if !t.Local {
			continue
		}
		a := Atom{Name: t.Decl.Name, Kind: t.Decl.Kind, Statement: t.Statement, Hypotheses: nonNil(t.Hyps),
			Proof: RenderProof(t.Decl.Proof), TypeDeps: nonNil(t.TypeDeps), ProofDeps: nonNil(t.ProofDeps),
			Certificates: nonNil(t.Certificates), Status: taint[t.Decl.Name]}
		a.Env = l.envDigest(append(slices.Clone(t.TypeDeps), t.ProofDeps...)).String()
		a.Hash = a.digest().String()
		out = append(out, a)
	}
	return out, nil
}

func nonNil(xs []string) []string {
	if xs == nil {
		return []string{}
	}
	return xs
}

func (a Atom) digest() hash.Hash {
	return hash.From(map[string]any{"name": a.Name, "kind": a.Kind, "statement": a.Statement, "hypotheses": a.Hypotheses,
		"proof": a.Proof, "type_deps": a.TypeDeps, "proof_deps": a.ProofDeps, "certificates": a.Certificates,
		"status": a.Status, "env": a.Env})
}

// envDigest is the content address of the named declarations' CORE.
func (l *Library) envDigest(names []string) hash.Hash {
	sort.Strings(names)
	names = slices.Compact(names)
	var md core.ModuleData
	md.Module = l.Module
	for _, n := range names {
		for i := range l.Data.Decls {
			if l.Data.Decls[i].Name == n {
				md.Decls = append(md.Decls, l.Data.Decls[i])
			}
		}
	}
	return hash.Bytes(core.Encode(md))
}

// Verify re-derives an atom from the module and replays its proof: the
// recorded digest must be the atom's content address, and the proof must
// check in the kernel.
func (l *Library) Verify(a Atom) error {
	if a.digest().String() != a.Hash {
		return fmt.Errorf("proof: atom %s: digest %s is not its content address", a.Name, a.Hash)
	}
	return l.prover.Check(a.Name)
}

// Statuses of a theorem's trust.
const (
	Proved      = "proved"      // kernel-checked here, from proved facts only
	Imported    = "imported"    // a library theorem the module re-certifies
	Conditional = "conditional" // proved under hypotheses (an assumed interface)
	Vacuous     = "vacuous"     // its hypotheses contradict each other
)

// Taint classifies every theorem (axiom-taint-track): vacuous when the
// kernel's prover refutes its hypotheses, conditional when it has
// hypotheses, imported when the library declares it, proved otherwise;
// a theorem citing a vacuous one is vacuous too.
func (l *Library) Taint() (map[string]string, error) {
	out := map[string]string{}
	for _, t := range l.Theorems {
		vac, err := l.prover.Vacuous(t.Decl.Name)
		if err != nil {
			return nil, err
		}
		switch {
		case vac:
			out[t.Decl.Name] = Vacuous
		case !t.Local:
			out[t.Decl.Name] = Imported
		case len(t.Hyps) > 0:
			out[t.Decl.Name] = Conditional
		default:
			out[t.Decl.Name] = Proved
		}
	}
	for changed := true; changed; {
		changed = false
		for _, t := range l.Theorems {
			if out[t.Decl.Name] == Vacuous {
				continue
			}
			for _, d := range t.ProofDeps {
				if out[d] == Vacuous {
					out[t.Decl.Name], changed = Vacuous, true
					break
				}
			}
		}
	}
	return out, nil
}

// CheckTaint rejects a vacuous local theorem at its declaration: a fact
// proved from contradictory hypotheses states nothing, and a proof citing
// it rests on an assumption mistaken for a fact.
func (l *Library) CheckTaint() (map[string]string, error) {
	taint, err := l.Taint()
	if err != nil {
		return nil, err
	}
	for _, t := range l.Theorems {
		if t.Local && taint[t.Decl.Name] == Vacuous {
			return nil, domains.Diagnostic(DiagCode, t.Decl.Span, "%s holds only vacuously: its hypotheses %s contradict each other (or it cites a theorem whose hypotheses do)",
				t.Decl.Name, strings.Join(t.Hyps, ", "))
		}
	}
	return taint, nil
}
