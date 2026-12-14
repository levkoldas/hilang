package proof

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// State is a proof state exactly as the kernel sees it (proof-state-
// serialize): an obligation of a declaration's body or a theorem's
// statement, under its hypotheses.
type State struct {
	Kind       string   `json:"kind"` // "obligation" or the theorem's kind
	Name       string   `json:"name"`
	Hypotheses []string `json:"hypotheses"`
	Goal       string   `json:"goal"`
	// Certificate is the content address of the certificate that
	// discharges an obligation.
	Certificate string `json:"certificate,omitempty"`
}

// States lists the module's proof states: its obligations in order, then
// its local theorems.
func (l *Library) States() []State {
	var out []State
	for _, o := range l.Data.Obligations {
		out = append(out, State{Kind: "obligation", Name: fmt.Sprintf("%d:%s", o.ID, o.Kind),
			Hypotheses: nonNil(o.Assumptions), Goal: o.Goal, Certificate: o.CertHash.String()})
	}
	for _, t := range l.Theorems {
		if t.Local {
			out = append(out, State{Kind: t.Decl.Kind, Name: t.Decl.Name, Hypotheses: nonNil(t.Hyps), Goal: t.Statement})
		}
	}
	return out
}

// CheckStates validates serialized states against the module: every
// obligation's certificate verifies on exactly the serialized goal and
// hypotheses, and every theorem's goal is the statement the kernel derives.
func (l *Library) CheckStates(states []State) error {
	certs := map[string]*core.Certificate{}
	for i := range l.Data.Certificates {
		c := &l.Data.Certificates[i]
		certs[c.Hash().String()] = c
	}
	for _, s := range states {
		if s.Kind == "obligation" {
			c := certs[s.Certificate]
			if c == nil {
				return fmt.Errorf("proof: obligation %s: no certificate %s in the module", s.Name, s.Certificate)
			}
			if err := core.VerifyCertificate(c, s.Goal, s.Hypotheses); err != nil {
				return fmt.Errorf("proof: obligation %s: %w", s.Name, err)
			}
			continue
		}
		goal, _, ok, err := l.prover.Statement(s.Name)
		if err != nil {
			return err
		}
		if ok && goal != s.Goal {
			return fmt.Errorf("proof: %s: serialized goal %s, the kernel's is %s", s.Name, s.Goal, goal)
		}
	}
	return nil
}

// Attempt is one kernel run of a script.
type Attempt struct {
	Script string `json:"script"`
	Proved bool   `json:"proved"`
	// Diagnostic is the kernel's reason when the script fails.
	Diagnostic string `json:"diagnostic,omitempty"`
}

func (l *Library) attempt(name string, s []core.Tactic) (Attempt, *core.Proof) {
	p, err := l.prover.Prove(name, s)
	a := Attempt{Script: render(s), Proved: err == nil}
	if err != nil {
		a.Diagnostic = err.Error()
	}
	return a, p
}

// CheckProposals kernel-checks every proposed script (tactic-policy-
// verify). A proposal the kernel does not accept is rejected at its
// theorem: a model's tactic is admitted only once the kernel checks it.
func (l *Library) CheckProposals() (map[string]any, bool, error) {
	out := map[string]any{}
	for _, t := range l.Theorems {
		if len(t.Proposed) == 0 {
			continue
		}
		var admitted []string
		for _, s := range t.Proposed {
			a, _ := l.attempt(t.Decl.Name, s.Tactics)
			if !a.Proved {
				return nil, true, domains.Diagnostic(DiagCode, t.Decl.Span, "%s: the proposed script %q is not admitted: %s", t.Decl.Name, s.Text, a.Diagnostic)
			}
			admitted = append(admitted, s.String())
		}
		out[t.Decl.Name] = admitted
	}
	return out, len(out) > 0, nil
}

// FailedAttempts re-runs every recorded failed attempt and returns the
// kernel's diagnostic for each (failed-attempt-reuse): the context the
// search avoids. An attempt that now succeeds is reported as proved.
func (l *Library) FailedAttempts() map[string][]Attempt {
	out := map[string][]Attempt{}
	for _, t := range l.Theorems {
		for _, s := range t.Failed {
			a, _ := l.attempt(t.Decl.Name, s.Tactics)
			out[t.Decl.Name] = append(out[t.Decl.Name], a)
		}
	}
	return out
}

// SearchResult is the outcome of the proof search for one theorem.
type SearchResult struct {
	Script      string `json:"script"`
	KernelCalls int    `json:"kernel_calls"`
	Avoided     int    `json:"avoided"`
	ProofSize   int    `json:"proof_size"`
	Recorded    int    `json:"recorded_size"`
}

// searchBudget bounds the kernel runs of one theorem's search.
const searchBudget = 48

// maxDepth bounds the tactics of a searched script.
const maxDepth = 3

type node struct {
	script   []core.Tactic
	children []*node
	visits   int
	value    float64
	expanded bool
	closed   bool // the script is complete: it proved, or failed outright
}

// Search runs AND–OR Monte-Carlo tree search over tactic scripts for each
// local theorem (mcts-proof-search): UCT selection, the actions being the
// kernel's tactics instantiated on the theorem (induction and case
// analysis on its parameters, unfolding the functions its statement
// mentions, rewriting with the laws before it, the deciders). Every
// expansion runs the kernel: a script that proves the statement scores 1;
// one that makes progress (the goal rewrites to a remaining goal) scores
// one half. Recorded failed attempts are never tried again. The result is
// the first proof the kernel accepts, already replay-verified.
func (l *Library) Search() (map[string]SearchResult, error) {
	out := map[string]SearchResult{}
	for _, t := range l.Theorems {
		if !t.Local || t.Statement == "" || t.Decl.Proof == nil || t.Decl.Proof.Kind == core.PExact {
			continue
		}
		avoid := map[string]bool{}
		for _, s := range t.Failed {
			avoid[s.String()] = true
		}
		actions := l.actions(t)
		root := &node{expanded: false}
		res := SearchResult{Recorded: ProofSize(t.Decl.Proof)}
		for res.KernelCalls < searchBudget && res.Script == "" {
			path := []*node{root}
			n := root
			for n.expanded && len(n.children) > 0 {
				n = uct(n)
				path = append(path, n)
			}
			if n.closed || len(n.script) >= maxDepth {
				n.closed = true
				backup(path, 0)
				if root.closed || allClosed(root) {
					break
				}
				continue
			}
			n.expanded = true
			var reward float64
			for _, a := range actions {
				s := append(slices.Clone(n.script), a)
				key := render(s)
				if avoid[key] {
					res.Avoided++
					continue
				}
				child := &node{script: s}
				n.children = append(n.children, child)
				if res.KernelCalls >= searchBudget {
					continue
				}
				res.KernelCalls++
				att, p := l.attempt(t.Decl.Name, s)
				switch {
				case att.Proved:
					res.Script, res.ProofSize = key, ProofSize(p)
					child.closed, child.value, child.visits = true, 1, 1
					reward = 1
				case strings.Contains(att.Diagnostic, "reduces to") || strings.Contains(att.Diagnostic, "leaves"):
					child.value, child.visits = 0.5, 1
					reward = max(reward, 0.5)
				default:
					child.closed, child.visits = true, 1
				}
				if res.Script != "" {
					break
				}
			}
			backup(path, reward)
		}
		out[t.Decl.Name] = res
	}
	return out, nil
}

func allClosed(n *node) bool {
	if !n.expanded {
		return n.closed
	}
	for _, c := range n.children {
		if !c.closed && !allClosed(c) {
			return false
		}
	}
	n.closed = true
	return true
}

func uct(n *node) *node {
	var best *node
	bestScore := math.Inf(-1)
	for _, c := range n.children {
		if c.closed && c.value < 1 {
			continue
		}
		score := math.Inf(1)
		if c.visits > 0 {
			score = c.value/float64(c.visits) + math.Sqrt2*math.Sqrt(math.Log(float64(n.visits+1))/float64(c.visits))
		}
		if score > bestScore {
			best, bestScore = c, score
		}
	}
	if best == nil {
		n.closed = true
		return n.children[0]
	}
	return best
}

func backup(path []*node, reward float64) {
	for _, n := range path {
		n.visits++
		n.value += reward
	}
}

// actions are the tactics the search may apply to t, deciders first.
func (l *Library) actions(t Theorem) []core.Tactic {
	acts := []core.Tactic{{Name: "omega"}, {Name: "simp"}, {Name: "refl"}, {Name: "assumption"}}
	for _, p := range t.Decl.Params {
		if p == nil || p.Mult == ir.Erased || p.Type == nil {
			continue
		}
		if p.Type.Kind == core.KCon && (p.Type.Name == "Nat" || l.isData(p.Type.Name)) {
			acts = append(acts, core.Tactic{Name: "induction", Args: []string{p.Name}})
		}
	}
	for _, f := range t.TypeDeps {
		if d := l.decl(f); d != nil && d.Kind == "fn" && d.Body != nil {
			acts = append(acts, core.Tactic{Name: "unfold", Args: []string{f}})
		}
	}
	laws := 0
	for _, o := range l.Theorems {
		if o.Decl == t.Decl {
			break
		}
		if o.Local && len(o.Hyps) == 0 && laws < 6 {
			acts = append(acts, core.Tactic{Name: "simp", Args: []string{o.Decl.Name}})
			laws++
		}
	}
	return acts
}

func (l *Library) decl(name string) *core.Decl {
	for i := range l.Data.Decls {
		if l.Data.Decls[i].Name == name {
			return &l.Data.Decls[i]
		}
	}
	return nil
}

func (l *Library) isData(name string) bool {
	d := l.decl(name)
	return d != nil && d.Kind == "data"
}
