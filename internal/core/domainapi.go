package core

import (
	"fmt"

	"hilang/internal/syntax"
)

// Entry points for the domain passes (internal/domains): the proof
// kernel, its tactics, its certificate checker and normalization by
// evaluation over an admitted module, so the proof-engineering and
// semantics passes decide with the procedures the kernel itself uses,
// never with a model of them.

// Tactic is one step of a tactic script: a tactic name and its arguments
// (`induction xs`, `simp append_nil`), as written inside `by { … }`.
type Tactic struct {
	Name string
	Args []string
}

// Prover is the proof kernel over one admitted module. It is not safe
// for concurrent use.
type Prover struct {
	md  *ModuleData
	env *proofEnv
	k   *kenv
}

// NewProver returns the kernel's proof environment of md, which must not
// change while the prover is in use.
func NewProver(md *ModuleData) *Prover {
	decls := make([]*Decl, len(md.Decls))
	for i := range md.Decls {
		decls[i] = &md.Decls[i]
	}
	k := moduleEnv(*md)
	return &Prover{md: md, env: newProofEnv(k, decls), k: k}
}

func (p *Prover) theorem(name string) (*Decl, int, error) {
	for i := range p.md.Decls {
		d := &p.md.Decls[i]
		if d.Name == name && (d.Kind == "theorem" || d.Kind == "lemma") {
			return d, i, nil
		}
	}
	return nil, 0, fmt.Errorf("core: %s is not a theorem of the module", name)
}

// Statement is the proposition theorem name asserts, in the kernel's
// canonical rendering, and the hypotheses of its context (the refinements
// of its parameters and its requires clauses); ok is false when the
// statement is a type proved by a value rather than a proposition.
func (p *Prover) Statement(name string) (goal string, hyps []string, ok bool, err error) {
	d, _, err := p.theorem(name)
	if err != nil {
		return "", nil, false, err
	}
	f, ok := theoremGoal(d)
	if !ok {
		return "", nil, false, nil
	}
	return f.String(), declContext(d).hyps, true, nil
}

// Prove runs a tactic script on the statement of theorem name, with the
// declarations before it in scope as during elaboration, and returns the
// proof once the kernel has checked it. An empty script runs the
// automation a proof block without tactics would.
func (p *Prover) Prove(name string, script []Tactic) (*Proof, error) {
	d, i, err := p.theorem(name)
	if err != nil {
		return nil, err
	}
	goal, ok := theoremGoal(d)
	if !ok {
		return nil, fmt.Errorf("core: the statement of %s is not a proposition", name)
	}
	saved := p.env.limit
	p.env.limit = i
	defer func() { p.env.limit = saved }()
	tactics := make([]syntax.Tactic, len(script))
	for k, t := range script {
		tactics[k] = syntax.Tactic{Name: t.Name, Args: t.Args, Span: d.Span}
	}
	tp := &tacticProver{env: p.env, source: p.md.Source}
	proof, err := tp.prove(goal, declContext(d), tactics)
	if err != nil {
		return nil, err
	}
	proof.Goal = goal.String()
	candidate := *d
	candidate.Proof = proof
	if err := p.env.checkTheorem(&candidate); err != nil {
		return nil, err
	}
	return proof, nil
}

// Check replays the recorded proof of theorem name in the kernel, against
// the statement the kernel derives from the declaration.
func (p *Prover) Check(name string) error {
	d, _, err := p.theorem(name)
	if err != nil {
		return err
	}
	return p.env.checkTheorem(d)
}

// Vacuous reports whether the hypotheses of theorem name contradict each
// other: the in-process prover certifies false from them (over ℤ, with
// the Int range facts of its integer parameters), so the theorem holds
// without saying anything.
func (p *Prover) Vacuous(name string) (bool, error) {
	d, _, err := p.theorem(name)
	if err != nil {
		return false, err
	}
	c := declContext(d)
	if len(c.hyps) == 0 {
		return false, nil
	}
	return contradicts(c.hyps, c.ints)
}

// NormalForm normalizes the body of the function name by evaluation (the
// kernel's definitional equality, nbe.go), its parameters neutral, and
// returns the read-back normal form and the number of δ-unfoldings it
// took: the NormCost of checking a conversion against the body.
func (p *Prover) NormalForm(name string) (string, int, error) {
	var d *Decl
	for i := range p.md.Decls {
		if p.md.Decls[i].Name == name && p.md.Decls[i].Body != nil {
			d = &p.md.Decls[i]
			break
		}
	}
	if d == nil {
		return "", 0, fmt.Errorf("core: %s is not a function of the module", name)
	}
	e := newEvaluator(p.k)
	var env *venv
	for lvl, b := range d.Params {
		env = &venv{name: b.Name, val: neutralVar(lvl, b.Name), parent: env}
	}
	nf := e.quote(e.eval(d.Body, env), len(d.Params))
	return nf, maxUnfolds - e.unfolds, nil
}

// VerifyCertificate re-checks an obligation's certificate independently
// of the module it was recorded in: its version, solver and checker, its
// goal and environment digests against the goal and hypotheses, and the
// replay of its refutation payload in exact arithmetic.
func VerifyCertificate(c *Certificate, goal string, hyps []string) error {
	return verifyCertificate(c, goal, hyps)
}

// BuiltinTypeArgs is the number of erased type arguments an application
// of builtin name carries before its runtime arguments in elaborated CORE
// (cap-strip and monomorphization remove them): the element type of the
// array builtins, the protocols of the channel builtins.
func BuiltinTypeArgs(name string) int {
	ty, ok := builtinType(name)
	n := 0
	for ok && ty != nil && ty.Kind == KPi && len(ty.Binds) > 0 && ty.Binds[0].Implicit {
		n++
		ty = ty.Args[0]
	}
	return n
}
