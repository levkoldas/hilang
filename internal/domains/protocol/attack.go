package protocol

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/ir"
)

// The active attacker. A model's roles are written in Alice-and-Bob style
// with the protocol's own names; each role is first compiled to the script
// its agent can execute (Mödersheim, "Algebraic Properties in Alice and Bob
// Notation", ARES 2009): what the agent can rebuild from its knowledge it
// checks, what it can decrypt with a key it holds it opens, everything else
// it receives into a variable it treats as opaque. The attacker then
// controls the network of a bounded number of sessions of every role
// (Sessions each), each session with its own fresh names: it delivers to a
// waiting session any message it can derive that matches the session's
// pattern, found by symbolic constraint solving (Millen and Shmatikov, CCS
// 2001; the lazy intruder of Basin, Mödersheim and Viganò, ESORICS 2003) —
// a pattern is unified with a message the attacker has analysed (replay,
// reflection, interleaving) or composed from derivable parts, and a
// variable is instantiated with a known term of its type or the attacker's
// own value of that type (typed model: sound for tagged protocols, Heather,
// Lowe and Schneider, CSFW 2000). Every interleaving of the sessions is
// explored; sends and events run as soon as they are enabled, which loses
// no attack since they only add knowledge and begin events.

// Sessions is the number of sessions of every role the attacker may
// interleave.
const Sessions = 2

// MaxRuns bounds the attacker's search; a search that exhausts it fails
// rather than accepting.
const MaxRuns = 1 << 17

// attackerName is the attacker's own value of atomic type.
const attackerName = "@e"

// Step is one step of a compiled script.
type Step struct {
	Op    string // send, recv, begin, end
	Event string // begin and end
	T     *Term  // with the script's variables
	Span  ir.Span
}

// Script is a role variant compiled for execution: the fresh names it
// generates, its steps over its own names and variables, the type (model
// term) of each variable, and the secrecy claims it can compute.
type Script struct {
	Role      string
	Generated []string
	Steps     []Step
	Types     map[string]*Term
	Claims    []Claim
}

// Claim is a secrecy claim as a role computes it. A session claims its
// secrets when it completes, as a claim event at the end of the role.
type Claim struct {
	Secret *Term // the model's claim
	T      *Term // in the role's names and variables
}

func isVar(t *Term) bool { return t.Fn == "" && strings.HasPrefix(t.Name, "?") }

// variant lists the actions of a role under one choice of branch arms.
func (pr Protocol) variants(role string) [][]Action {
	var acts []Action
	branches := map[int]bool{}
	for _, a := range pr.Actions {
		if a.Role == role && !a.Impl {
			acts = append(acts, a)
			for _, g := range a.Guards {
				branches[g.Branch] = true
			}
		}
	}
	ids := slices.Sorted(maps.Keys(branches))
	var out [][]Action
	for choice := range 1 << len(ids) {
		arm := map[int]int{}
		for i, b := range ids {
			arm[b] = choice >> i & 1
		}
		var v []Action
		for _, a := range acts {
			if !slices.ContainsFunc(a.Guards, func(g domains.Guard) bool { return arm[g.Branch] != g.Arm }) {
				v = append(v, a)
			}
		}
		out = append(out, v)
	}
	return out
}

// compiler compiles one role variant.
type compiler struct {
	pr        Protocol
	role      string
	known     []*Term         // the agent's knowledge in the model's names
	mapping   []varMap        // received model terms and their variables
	generated map[string]bool // fresh names the role generates
	mentioned map[string]bool // fresh names the role has seen
	types     map[string]*Term
}

type varMap struct {
	model *Term
	v     *Term
}

func (c *compiler) knowledge() *Knowledge { return NewKnowledge(c.known) }

// translate writes a model term the agent rebuilds in its own names and
// variables.
func (c *compiler) translate(t *Term) (*Term, error) {
	s := t.String()
	for _, m := range c.mapping {
		if m.model.String() == s {
			return m.v, nil
		}
	}
	if t.Fn == "exp" {
		for _, m := range c.mapping {
			if m.model.Fn != "exp" || m.model.Args[0].String() != t.Args[0].String() {
				continue
			}
			if rest, ok := subtract(t.Args[1:], m.model.Args[1:]); ok {
				if len(rest) == 0 {
					return m.v, nil
				}
				out := &Term{Fn: "exp", Args: []*Term{m.v}, Span: t.Span}
				for _, f := range rest {
					x, err := c.translate(f)
					if err != nil {
						return nil, err
					}
					out.Args = append(out.Args, x)
				}
				return normalize(out), nil
			}
		}
	}
	if t.Fn == "" {
		if c.pr.Fresh[t.Name] && !c.generated[t.Name] {
			return nil, fmt.Errorf("role %s uses %s, which it neither generates nor receives", c.role, t.Name)
		}
		return t, nil
	}
	out := &Term{Fn: t.Fn, Span: t.Span}
	for _, a := range t.Args {
		x, err := c.translate(a)
		if err != nil {
			return nil, err
		}
		out.Args = append(out.Args, x)
	}
	return normalize(out), nil
}

// pattern compiles a received model term: what the agent can rebuild it
// checks, pairs and ciphertexts under keys it holds it opens, the rest is
// a fresh variable.
func (c *compiler) pattern(t *Term) (*Term, error) {
	if c.knowledge().Derives(t) {
		return c.translate(t)
	}
	switch t.Fn {
	case "pair":
		l, err := c.pattern(t.Args[0])
		if err != nil {
			return nil, err
		}
		c.known = append(c.known, t.Args[0])
		r, err := c.pattern(t.Args[1])
		if err != nil {
			return nil, err
		}
		c.known = append(c.known, t.Args[1])
		return &Term{Fn: "pair", Args: []*Term{l, r}, Span: t.Span}, nil
	case "enc":
		if c.knowledge().Derives(t.Args[0]) {
			key, err := c.translate(t.Args[0])
			if err != nil {
				return nil, err
			}
			m, err := c.pattern(t.Args[1])
			if err != nil {
				return nil, err
			}
			c.known = append(c.known, t.Args[1])
			return &Term{Fn: "enc", Args: []*Term{key, m}, Span: t.Span}, nil
		}
	case "aenc":
		if key := t.Args[0]; key.Fn == "pk" && c.knowledge().Derives(key.Args[0]) {
			k, err := c.translate(key)
			if err != nil {
				return nil, err
			}
			m, err := c.pattern(t.Args[1])
			if err != nil {
				return nil, err
			}
			c.known = append(c.known, t.Args[1])
			return &Term{Fn: "aenc", Args: []*Term{k, m}, Span: t.Span}, nil
		}
	}
	v := &Term{Name: "?" + c.role + strconv.Itoa(len(c.mapping)), Span: t.Span}
	c.mapping = append(c.mapping, varMap{t, v})
	c.types[v.Name] = t
	return v, nil
}

func (c *compiler) mention(t *Term, generate bool) {
	names := map[string]bool{}
	atoms(t, names)
	for _, n := range slices.Sorted(maps.Keys(names)) {
		if !c.pr.Fresh[n] || c.mentioned[n] {
			continue
		}
		c.mentioned[n] = true
		if generate {
			c.generated[n] = true
			c.known = append(c.known, &Term{Name: n})
		}
	}
}

// Compile compiles every variant of every role. A role using a fresh name
// it neither generates nor receives is rejected at the step.
func (pr Protocol) Compile() ([]Script, error) {
	var out []Script
	for _, role := range pr.Roles {
		for _, acts := range pr.variants(role) {
			c := &compiler{pr: pr, role: role, generated: map[string]bool{}, mentioned: map[string]bool{}, types: map[string]*Term{}}
			for n := range pr.LongTerm {
				c.known = append(c.known, &Term{Name: n})
			}
			for _, a := range acts {
				for _, t := range a.Terms {
					public := map[string]bool{}
					atoms(t, public)
					for n := range public {
						if !pr.Fresh[n] && !pr.LongTerm[n] {
							c.known = append(c.known, &Term{Name: n})
						}
					}
				}
			}
			sc := Script{Role: role, Types: c.types}
			for _, a := range acts {
				st := Step{Op: a.Op, Span: a.Span}
				msg := a.Terms[len(a.Terms)-1]
				if a.Op == "begin" || a.Op == "end" {
					st.Event = a.Terms[0].Name
				}
				var err error
				if a.Op == "recv" {
					c.mention(msg, false)
					st.T, err = c.pattern(msg)
					c.known = append(c.known, msg)
				} else {
					c.mention(msg, true)
					st.T, err = c.translate(msg)
				}
				if err != nil {
					return nil, domains.Diagnostic(DiagCode, a.Span, "%s: %v", pr.Decl, err)
				}
				sc.Steps = append(sc.Steps, st)
			}
			k := c.knowledge()
			for _, s := range pr.Secrets {
				if k.Derives(s) {
					if t, err := c.translate(s); err == nil {
						sc.Claims = append(sc.Claims, Claim{Secret: s, T: t})
					}
				}
			}
			for n := range c.generated {
				sc.Generated = append(sc.Generated, n)
			}
			slices.Sort(sc.Generated)
			out = append(out, sc)
		}
	}
	for _, s := range pr.Secrets {
		if !slices.ContainsFunc(out, func(sc Script) bool {
			return slices.ContainsFunc(sc.Claims, func(c Claim) bool { return c.Secret == s })
		}) {
			return nil, domains.Diagnostic(DiagCode, s.Span, "%s: no role computes the secret %s", pr.Decl, s)
		}
	}
	return out, nil
}

// session is one instance of a script: its fresh names and variables
// carry the session's suffix.
type session struct {
	script *Script
	id     string
	steps  []Step
	claims []Claim
	types  map[string]*Term
}

func rename(t *Term, suffix string, generated map[string]bool) *Term {
	if t.Fn == "" {
		if isVar(t) || generated[t.Name] {
			return &Term{Name: t.Name + suffix, Span: t.Span}
		}
		return t
	}
	out := &Term{Fn: t.Fn, Span: t.Span}
	for _, a := range t.Args {
		out.Args = append(out.Args, rename(a, suffix, generated))
	}
	return out
}

func instantiate(sc *Script, n int) *session {
	suffix := "#" + strconv.Itoa(n)
	gen := map[string]bool{}
	for _, g := range sc.Generated {
		gen[g] = true
	}
	s := &session{script: sc, id: sc.Role + suffix, types: map[string]*Term{}}
	for _, st := range sc.Steps {
		st.T = rename(st.T, suffix, gen)
		s.steps = append(s.steps, st)
	}
	for _, c := range sc.Claims {
		s.claims = append(s.claims, Claim{Secret: c.Secret, T: rename(c.T, suffix, gen)})
	}
	for v, t := range sc.Types {
		s.types[v+suffix] = t
	}
	return s
}

// substitute applies σ and normalizes.
func apply(t *Term, sigma map[string]*Term) *Term {
	if t.Fn == "" {
		if b, ok := sigma[t.Name]; ok && isVar(t) {
			return b
		}
		return t
	}
	out := &Term{Fn: t.Fn, Span: t.Span}
	for _, a := range t.Args {
		out.Args = append(out.Args, apply(a, sigma))
	}
	return normalize(out)
}

func ground(t *Term) bool {
	if isVar(t) {
		return false
	}
	for _, a := range t.Args {
		if !ground(a) {
			return false
		}
	}
	return true
}

func extend(sigma map[string]*Term, v string, t *Term) map[string]*Term {
	out := make(map[string]*Term, len(sigma)+1)
	for k, x := range sigma {
		out[k] = x
	}
	out[v] = t
	return out
}

// unify matches the pattern p against the ground term t under σ; a
// variable exponent base matches the part of a Diffie–Hellman term the
// pattern's own factors leave.
func unify(p, t *Term, sigma map[string]*Term) (map[string]*Term, bool) {
	p = apply(p, sigma)
	if isVar(p) {
		return extend(sigma, p.Name, t), true
	}
	if p.Fn == "" || t.Fn == "" {
		return sigma, p.Fn == "" && t.Fn == "" && p.Name == t.Name
	}
	if p.Fn != t.Fn {
		return nil, false
	}
	if p.Fn == "exp" && isVar(p.Args[0]) {
		rest, ok := subtract(t.Args[1:], p.Args[1:])
		if !ok {
			return nil, false
		}
		base := t.Args[0]
		if len(rest) > 0 {
			base = normalize(&Term{Fn: "exp", Args: append([]*Term{t.Args[0]}, rest...)})
		}
		return extend(sigma, p.Args[0].Name, base), true
	}
	if len(p.Args) != len(t.Args) {
		return nil, false
	}
	for i := range p.Args {
		var ok bool
		if sigma, ok = unify(p.Args[i], t.Args[i], sigma); !ok {
			return nil, false
		}
	}
	return sigma, true
}

// sameType reports whether t has the type of the model term u: atoms are
// one type, Diffie–Hellman terms are typed by their base, other terms by
// their constructor.
func sameType(u, t *Term) bool {
	if u.Fn != t.Fn {
		return false
	}
	return u.Fn != "exp" || u.Args[0].String() == t.Args[0].String()
}

// forged is the attacker's own value of the type of u.
func forged(u *Term) *Term {
	e := &Term{Name: attackerName}
	switch u.Fn {
	case "":
		return e
	case "exp":
		return &Term{Fn: "exp", Args: []*Term{u.Args[0], e}}
	case "pk":
		return &Term{Fn: "pk", Args: []*Term{e}}
	}
	out := &Term{Fn: u.Fn}
	for _, a := range u.Args {
		out.Args = append(out.Args, forged(a))
	}
	return normalize(out)
}

// solve lists the substitutions under which the attacker with knowledge k
// derives p.
func (s *search) solve(p *Term, sigma map[string]*Term, k *Knowledge, types map[string]*Term) []map[string]*Term {
	p = apply(p, sigma)
	if ground(p) {
		if k.Derives(p) {
			return []map[string]*Term{sigma}
		}
		return nil
	}
	var out []map[string]*Term
	if isVar(p) {
		u := types[p.Name]
		for _, t := range k.list() {
			if sameType(u, t) {
				out = append(out, extend(sigma, p.Name, t))
			}
		}
		if f := forged(u); k.Derives(f) {
			out = append(out, extend(sigma, p.Name, f))
		}
		return out
	}
	for _, t := range k.list() {
		if s2, ok := unify(p, t, sigma); ok {
			out = append(out, s2)
		}
	}
	switch p.Fn {
	case "pair", "enc", "aenc", "h", "pk", "exp":
		partial := []map[string]*Term{sigma}
		for _, a := range p.Args {
			var next []map[string]*Term
			for _, s1 := range partial {
				next = append(next, s.solve(a, s1, k, types)...)
			}
			partial = next
		}
		out = append(out, partial...)
	}
	seen := map[string]bool{}
	uniq := out[:0]
	for _, x := range out {
		key := sigmaKey(x)
		if !seen[key] {
			seen[key] = true
			uniq = append(uniq, x)
		}
	}
	return uniq
}

func sigmaKey(sigma map[string]*Term) string {
	keys := make([]string, 0, len(sigma))
	for k := range sigma {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var b strings.Builder
	for _, k := range keys {
		b.WriteString(k + "=" + sigma[k].String() + ";")
	}
	return b.String()
}

// Goal selects what an attack is.
type Goal int

const (
	// Secrecy: a completed session's claim is derivable.
	Secrecy Goal = 1 << iota
	// Agreement: an end event without a distinct earlier begin of the same
	// event and term (injective agreement, Lowe 1997).
	Agreement
	// Names: a fresh or long-term name becomes derivable.
	Names
	// Forward: a completed session's claim becomes derivable once every
	// long-term name is revealed.
	Forward
)

// Attack is an attack the search found.
type Attack struct {
	Goal  Goal
	What  string
	Span  ir.Span
	Trace []string
}

// Analysis is the outcome of a search.
type Analysis struct {
	Sessions int
	Runs     int // explored states
	Attack   *Attack
}

type state struct {
	pc     []int
	sigma  map[string]*Term
	known  []*Term
	begins []string
	used   []bool
	trace  []string
}

type search struct {
	pr       Protocol
	sessions []*session
	goals    Goal
	runs     int
	attack   *Attack
	names    []string
	visited  map[string]bool
}

// key identifies a state up to the order of its steps: the attacker's
// knowledge follows from the steps each session has taken under the
// substitution, so interleavings reaching the same positions, bindings and
// multiset of begin events (matched or not) are explored once.
func (st *state) key() string {
	var b strings.Builder
	for _, pc := range st.pc {
		b.WriteString(strconv.Itoa(pc))
		b.WriteByte(',')
	}
	b.WriteString(sigmaKey(st.sigma))
	matched := make([]string, len(st.begins))
	for i, e := range st.begins {
		matched[i] = strconv.FormatBool(st.used[i]) + e
	}
	slices.Sort(matched)
	b.WriteString(strings.Join(matched, ";"))
	return b.String()
}

// Analyze searches every interleaving of Sessions sessions of every role
// for an attack on goals.
func (pr Protocol) Analyze(goals Goal) (Analysis, error) {
	scripts, err := pr.Compile()
	if err != nil {
		return Analysis{}, err
	}
	var names []string
	for n := range pr.Fresh {
		names = append(names, n)
	}
	for n := range pr.LongTerm {
		names = append(names, n)
	}
	slices.Sort(names)
	public := map[string]bool{attackerName: true}
	for _, sc := range scripts {
		for _, st := range sc.Steps {
			atoms(st.T, public)
		}
	}
	for _, t := range pr.Known {
		atoms(t, public)
	}
	var initial []*Term
	for _, n := range slices.Sorted(maps.Keys(public)) {
		if !pr.Fresh[n] && !pr.LongTerm[n] && !strings.HasPrefix(n, "?") {
			initial = append(initial, &Term{Name: n})
		}
	}
	initial = append(initial, pr.Known...)
	// Every role runs Sessions sessions, each in one of the role's
	// variants (its branch choices); sessions of a role are symmetric, so
	// each multiset of variants is searched once.
	byRole := map[string][]*Script{}
	for i := range scripts {
		byRole[scripts[i].Role] = append(byRole[scripts[i].Role], &scripts[i])
	}
	var choices [][][]*Script // per role, the multisets of its variants
	for _, role := range pr.Roles {
		choices = append(choices, multisets(byRole[role], Sessions))
	}
	out := Analysis{}
	pick := make([]int, len(choices))
	for {
		s := &search{pr: pr, goals: goals, visited: map[string]bool{}, names: names}
		for r, c := range choices {
			for _, sc := range c[pick[r]] {
				s.sessions = append(s.sessions, instantiate(sc, len(s.sessions)+1))
			}
		}
		st := &state{pc: make([]int, len(s.sessions)), sigma: map[string]*Term{}, known: slices.Clone(initial)}
		err := s.explore(st)
		out.Sessions, out.Runs = len(s.sessions), out.Runs+s.runs
		if err != nil || s.attack != nil {
			out.Attack = s.attack
			return out, err
		}
		if out.Runs > MaxRuns {
			return out, domains.Diagnostic(DiagCode, pr.Span, "%s: the attacker search exceeded %d states", pr.Decl, MaxRuns)
		}
		r := 0
		for ; r < len(pick); r++ {
			if pick[r]++; pick[r] < len(choices[r]) {
				break
			}
			pick[r] = 0
		}
		if r == len(pick) {
			return out, nil
		}
	}
}

// multisets lists the multisets of size n over xs.
func multisets(xs []*Script, n int) [][]*Script {
	if n == 0 {
		return [][]*Script{nil}
	}
	var out [][]*Script
	for i, x := range xs {
		for _, rest := range multisets(xs[i:], n-1) {
			out = append(out, append([]*Script{x}, rest...))
		}
	}
	return out
}

func (st *state) clone() *state {
	return &state{pc: slices.Clone(st.pc), sigma: st.sigma, known: slices.Clone(st.known), begins: slices.Clone(st.begins),
		used: slices.Clone(st.used), trace: slices.Clone(st.trace)}
}

func (s *search) fail(st *state, g Goal, span ir.Span, what string) {
	if s.attack == nil {
		s.attack = &Attack{Goal: g, What: what, Span: span, Trace: slices.Clone(st.trace)}
	}
}

// advance runs every enabled send and event; it reports false once an
// attack is found.
func (s *search) advance(st *state) bool {
	for progress := true; progress; {
		progress = false
		for i, ss := range s.sessions {
			for st.pc[i] < len(ss.steps) && ss.steps[st.pc[i]].Op != "recv" {
				step := ss.steps[st.pc[i]]
				t := apply(step.T, st.sigma)
				switch step.Op {
				case "send":
					st.known = append(st.known, t)
					st.trace = append(st.trace, ss.id+" sends "+t.String())
				case "begin":
					st.begins = append(st.begins, step.Event+"|"+t.String())
					st.used = append(st.used, false)
					st.trace = append(st.trace, ss.id+" begins "+step.Event+"("+t.String()+")")
				case "end":
					st.trace = append(st.trace, ss.id+" ends "+step.Event+"("+t.String()+")")
					key := step.Event + "|" + t.String()
					matched := false
					for j, b := range st.begins {
						if b == key && !st.used[j] {
							st.used[j], matched = true, true
							break
						}
					}
					if !matched && s.goals&Agreement != 0 {
						s.fail(st, Agreement, step.Span, fmt.Sprintf("%s ends %s(%s) with no distinct earlier begin", ss.id, step.Event, t))
						return false
					}
				}
				st.pc[i]++
				progress = true
			}
		}
	}
	return s.check(st)
}

// check tests the secrecy goals in st.
func (s *search) check(st *state) bool {
	k := NewKnowledge(st.known)
	if s.goals&Names != 0 {
		for _, ss := range s.sessions {
			for _, n := range s.names {
				name := n
				if slices.Contains(ss.script.Generated, n) {
					name = n + strings.TrimPrefix(ss.id, ss.script.Role)
				}
				if k.Derives(&Term{Name: name}) {
					s.fail(st, Names, s.pr.NameSpans[n], fmt.Sprintf("the attacker learns %s", name))
					return false
				}
			}
		}
	}
	if s.goals&(Secrecy|Forward) == 0 {
		return true
	}
	var compromised *Knowledge
	if s.goals&Forward != 0 {
		extra := slices.Clone(st.known)
		for n := range s.pr.LongTerm {
			extra = append(extra, &Term{Name: n})
		}
		compromised = NewKnowledge(extra)
	}
	for i, ss := range s.sessions {
		for _, c := range ss.claims {
			t := apply(c.T, st.sigma)
			if !ground(t) {
				continue
			}
			done := st.pc[i] == len(ss.steps)
			if s.goals&Secrecy != 0 && done && k.Derives(t) {
				s.fail(st, Secrecy, c.Secret.Span, fmt.Sprintf("the attacker derives %s's secret %s = %s", ss.id, c.Secret, t))
				return false
			}
			if s.goals&Forward != 0 && done && compromised.Derives(t) {
				s.fail(st, Forward, c.Secret.Span, fmt.Sprintf("revealing the long-term keys after %s completes discloses its secret %s = %s", ss.id, c.Secret, t))
				return false
			}
		}
	}
	return true
}

func (s *search) explore(st *state) error {
	if k := st.key(); s.visited[k] {
		return nil
	} else {
		s.visited[k] = true
	}
	s.runs++
	if s.runs > MaxRuns {
		return domains.Diagnostic(DiagCode, s.pr.Span, "%s: the attacker search exceeded %d states", s.pr.Decl, MaxRuns)
	}
	if !s.advance(st) {
		return nil
	}
	k := NewKnowledge(st.known)
	for i, ss := range s.sessions {
		if st.pc[i] >= len(ss.steps) {
			continue
		}
		step := ss.steps[st.pc[i]]
		for _, sigma := range s.solve(step.T, st.sigma, k, ss.types) {
			next := st.clone()
			next.sigma = sigma
			next.pc[i]++
			next.trace = append(next.trace, ss.id+" receives "+apply(step.T, sigma).String())
			if err := s.explore(next); err != nil {
				return err
			}
			if s.attack != nil {
				return nil
			}
		}
	}
	return nil
}

// Diagnostic renders an attack at its source span.
func (a *Attack) Diagnostic(decl string) error {
	return domains.Diagnostic(DiagCode, a.Span, "%s: %s; attack: %s", decl, a.What, strings.Join(a.Trace, ", "))
}
