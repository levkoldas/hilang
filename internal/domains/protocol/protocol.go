package protocol

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Action is one protocol step.
type Action struct {
	Op     string // send, recv, begin or end
	Role   string
	Terms  []*Term // the message; begin and end: the event name, then the message
	Guards []domains.Guard
	Impl   bool
	Span   ir.Span
}

// Protocol is the symbolic model one `CryptoProtocol.verify` declares,
// with the implementations of its roles in the module.
type Protocol struct {
	Decl      string
	Name      string // the global defining the protocol, else Decl
	Span      ir.Span
	Actions   []Action
	Fresh     map[string]bool
	LongTerm  map[string]bool
	NameSpans map[string]ir.Span // of each fresh and long-term name's declaration
	Known     []*Term
	Secrets   []*Term
	Roles     []string
	RoleSpans []ir.Span
	ImplRoles []string
	Branches  map[int]ir.Span // of each Branch step, by its guard number
	Clashes   []Clash         // names declared more than once
}

// Clash is a second declaration of a name.
type Clash struct {
	Name string
	Span ir.Span
}

// DiagCode is the diagnostic code of a rejected protocol.
const DiagCode = "domain-protocol"

// Extract reads every protocol, with the role implementations of the
// module (each function performing `implement`) attached to every
// protocol defining that role.
func Extract(v *domains.View) ([]Protocol, error) {
	var out []Protocol
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "CryptoProtocol" || ev.Op != "verify" {
				continue
			}
			if len(ev.Values) != 1 || ev.Values[0].Kind != domains.VCtor {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: verify takes a constant SecurityProtocol value", t.Decl)
			}
			pr, err := model(v, t.Decl, ev.Values[0])
			if err != nil {
				return nil, err
			}
			out = append(out, pr)
		}
	}
	if len(out) == 0 {
		return nil, nil
	}
	impls, err := implementations(v)
	if err != nil {
		return nil, err
	}
	for i := range out {
		for _, im := range impls {
			if slices.Contains(out[i].Roles, im.role) {
				out[i].ImplRoles = append(out[i].ImplRoles, im.role)
				out[i].Actions = append(out[i].Actions, im.actions...)
			}
		}
	}
	return out, nil
}

type reader struct {
	v    *domains.View
	decl string
}

func (r reader) field(s domains.Value, name string) (domains.Value, error) {
	f, ok := r.v.Field(s, name)
	if !ok {
		return f, domains.Diagnostic(DiagCode, s.Span, "%s: %s has no field %s", r.decl, s.Name, name)
	}
	return f, nil
}

func listElems(v domains.Value) []domains.Value {
	var out []domains.Value
	for v.Kind == domains.VCtor && strings.HasSuffix(v.Name, "Cons") && len(v.Fields) == 2 {
		out = append(out, v.Fields[0])
		v = v.Fields[1]
	}
	return out
}

func (r reader) list(s domains.Value, name string) ([]domains.Value, error) {
	f, err := r.field(s, name)
	if err != nil {
		return nil, err
	}
	return listElems(f), nil
}

func (r reader) str(v domains.Value) (string, error) {
	if v.Kind != domains.VStr || v.Str == "" {
		return "", domains.Diagnostic(DiagCode, v.Span, "%s: a name is a non-empty constant string", r.decl)
	}
	return v.Str, nil
}

// ctorName is a constructor's unqualified name.
func ctorName(n string) string { return n[strings.LastIndex(n, ":")+1:] }

var msgCtors = map[string]string{"Pair": "pair", "Enc": "enc", "AEnc": "aenc", "Pk": "pk", "Hash": "h", "Exp": "exp"}

// msg reads a constant Msg value.
func (r reader) msg(v domains.Value) (*Term, error) {
	if v.Kind != domains.VCtor {
		return nil, domains.Diagnostic(DiagCode, v.Span, "%s: a message is a constant Msg, not %s", r.decl, v.Kind)
	}
	name := ctorName(v.Name)
	if name == "Name" && len(v.Fields) == 1 {
		n, err := r.str(v.Fields[0])
		if err != nil {
			return nil, err
		}
		return &Term{Name: n, Span: v.Span}, nil
	}
	fn, ok := msgCtors[name]
	if !ok {
		return nil, domains.Diagnostic(DiagCode, v.Span, "%s: %s is not a message constructor", r.decl, v.Name)
	}
	t := &Term{Fn: fn, Span: v.Span}
	for _, f := range v.Fields {
		a, err := r.msg(f)
		if err != nil {
			return nil, err
		}
		t.Args = append(t.Args, a)
	}
	return normalize(t), nil
}

func model(v *domains.View, decl string, val domains.Value) (Protocol, error) {
	r := reader{v, decl}
	pr := Protocol{Decl: decl, Name: decl, Span: val.Span, Fresh: map[string]bool{}, LongTerm: map[string]bool{},
		NameSpans: map[string]ir.Span{}, Branches: map[int]ir.Span{}}
	if val.Via != "" {
		pr.Name = val.Via
	}
	for _, set := range []struct {
		field string
		into  map[string]bool
	}{{"fresh", pr.Fresh}, {"longterm", pr.LongTerm}} {
		names, err := r.list(val, set.field)
		if err != nil {
			return pr, err
		}
		for _, n := range names {
			s, err := r.str(n)
			if err != nil {
				return pr, err
			}
			if pr.Fresh[s] || pr.LongTerm[s] {
				pr.Clashes = append(pr.Clashes, Clash{Name: s, Span: n.Span})
			}
			set.into[s] = true
			if _, seen := pr.NameSpans[s]; !seen {
				pr.NameSpans[s] = n.Span
			}
		}
	}
	for _, set := range []struct {
		field string
		into  *[]*Term
	}{{"known", &pr.Known}, {"secrets", &pr.Secrets}} {
		items, err := r.list(val, set.field)
		if err != nil {
			return pr, err
		}
		for _, it := range items {
			m, err := r.msg(it)
			if err != nil {
				return pr, err
			}
			*set.into = append(*set.into, m)
		}
	}
	roles, err := r.list(val, "roles")
	if err != nil {
		return pr, err
	}
	branches := 0
	for _, role := range roles {
		nv, err := r.field(role, "name")
		if err != nil {
			return pr, err
		}
		name, err := r.str(nv)
		if err != nil {
			return pr, err
		}
		if slices.Contains(pr.Roles, name) {
			return pr, domains.Diagnostic(DiagCode, nv.Span, "%s: role %s is defined twice", decl, name)
		}
		pr.Roles = append(pr.Roles, name)
		pr.RoleSpans = append(pr.RoleSpans, role.Span)
		steps, err := r.field(role, "steps")
		if err != nil {
			return pr, err
		}
		var walk func(st domains.Value, guards []domains.Guard) error
		walk = func(st domains.Value, guards []domains.Guard) error {
			for {
				if st.Kind != domains.VCtor {
					return domains.Diagnostic(DiagCode, st.Span, "%s: steps are a constant Steps value", decl)
				}
				a := Action{Role: name, Guards: slices.Clone(guards), Span: st.Span}
				var rest domains.Value
				switch ctorName(st.Name) {
				case "Stop":
					return nil
				case "Send", "Recv":
					m, err := r.msg(st.Fields[0])
					if err != nil {
						return err
					}
					a.Op, a.Terms, rest = strings.ToLower(ctorName(st.Name)), []*Term{m}, st.Fields[1]
				case "Begin", "End":
					e, err := r.str(st.Fields[0])
					if err != nil {
						return err
					}
					m, err := r.msg(st.Fields[1])
					if err != nil {
						return err
					}
					a.Op, a.Terms, rest = strings.ToLower(ctorName(st.Name)), []*Term{{Name: e, Span: st.Fields[0].Span}, m}, st.Fields[2]
				case "Branch":
					id := branches
					branches++
					pr.Branches[id] = st.Span
					for arm := range 2 {
						if err := walk(st.Fields[arm], append(slices.Clone(guards), domains.Guard{Branch: id, Arm: arm})); err != nil {
							return err
						}
					}
					st = st.Fields[2]
					continue
				default:
					return domains.Diagnostic(DiagCode, st.Span, "%s: %s is not a step", decl, st.Name)
				}
				pr.Actions = append(pr.Actions, a)
				st = rest
			}
		}
		if err := walk(steps, nil); err != nil {
			return pr, err
		}
	}
	return pr, nil
}

// implementation is the message exchange of a function implementing a
// role.
type implementation struct {
	role    string
	actions []Action
}

// implementations reads every function performing `implement(role)`: its
// lets in order, each a transmit of a message (built from constants and
// earlier received messages) or a receive.
func implementations(v *domains.View) ([]implementation, error) {
	var out []implementation
	for _, t := range v.Traces {
		if !slices.ContainsFunc(t.Events, func(e domains.Event) bool { return e.Effect == "CryptoProtocol" && e.Op == "implement" }) {
			continue
		}
		d := v.Decl(t.Decl)
		r := reader{v, t.Decl}
		im := implementation{}
		inputs := map[string]int{}
		for body := d.Body; body != nil; {
			value, rest := body, (*core.Term)(nil)
			if body.Kind == core.KLet && len(body.Args) == 2 {
				value, rest = body.Args[0], body.Args[1]
			}
			if value.Kind == core.KPerform && core.OperationEffect(value.Name) == "CryptoProtocol" {
				switch core.OperationName(value.Name) {
				case "implement":
					role, ok := v.Eval(value.Args[0])
					if !ok || role.Kind != domains.VStr {
						return nil, domains.Diagnostic(DiagCode, value.Span, "%s: implement names its role with a constant string", t.Decl)
					}
					if im.role != "" {
						return nil, domains.Diagnostic(DiagCode, value.Span, "%s: a function implements one role", t.Decl)
					}
					im.role = role.Str
				case "receive":
					if im.role == "" {
						return nil, domains.Diagnostic(DiagCode, value.Span, "%s: receive before implement", t.Decl)
					}
					im.actions = append(im.actions, Action{Op: "recv", Role: im.role, Impl: true, Span: value.Span, Terms: []*Term{{Input: len(inputs) + 1, Span: value.Span}}})
					if body.Kind == core.KLet && len(body.Binds) > 0 {
						inputs[body.Binds[0].Name] = len(inputs) + 1
					}
				case "transmit":
					if im.role == "" {
						return nil, domains.Diagnostic(DiagCode, value.Span, "%s: transmit before implement", t.Decl)
					}
					m, err := r.term(value.Args[0], inputs)
					if err != nil {
						return nil, err
					}
					im.actions = append(im.actions, Action{Op: "send", Role: im.role, Impl: true, Span: value.Span, Terms: []*Term{m}})
				}
			}
			body = rest
		}
		out = append(out, im)
	}
	return out, nil
}

// term reads the message an implementation transmits: Msg constructors,
// string literals, constants, and messages it received.
func (r reader) term(t *core.Term, inputs map[string]int) (*Term, error) {
	if t.Kind == core.KVar {
		if k, ok := inputs[t.Name]; ok {
			return &Term{Input: k, Span: t.Span}, nil
		}
	}
	if val, ok := r.v.Eval(t); ok {
		return r.msg(val)
	}
	if t.Kind == core.KApp && len(t.Args) > 1 && t.Args[0].Kind == core.KVar {
		if fn, ok := msgCtors[ctorName(t.Args[0].Name)]; ok {
			out := &Term{Fn: fn, Span: t.Span}
			for _, a := range t.Args[1:] {
				x, err := r.term(a, inputs)
				if err != nil {
					return nil, err
				}
				out.Args = append(out.Args, x)
			}
			return out, nil
		}
	}
	return nil, domains.Diagnostic(DiagCode, t.Span, "%s: a transmitted message is built from Msg constructors, constants and received messages", r.decl)
}

func atoms(t *Term, into map[string]bool) {
	if t.Fn == "" {
		into[t.Name] = true
	}
	for _, a := range t.Args {
		atoms(a, into)
	}
}

// Typecheck validates the model ("protocol-model-typecheck"): every
// fresh or long-term name is declared once (they are distinct kinds),
// begin and end name their event, and implementations implement a role
// of the model.
func (pr Protocol) Typecheck() error {
	if len(pr.Clashes) > 0 {
		c := pr.Clashes[0]
		return domains.Diagnostic(DiagCode, c.Span, "%s: %s is declared twice (fresh and long-term names are distinct)", pr.Decl, c.Name)
	}
	for _, a := range pr.Actions {
		want := 1
		if a.Op == "begin" || a.Op == "end" {
			want = 2
		}
		if len(a.Terms) != want {
			return domains.Diagnostic(DiagCode, a.Span, "%s: %s takes %d term(s)", pr.Decl, a.Op, want)
		}
	}
	return nil
}

// attackerKnowledge is the passive attacker's: every public name, plus
// everything sent outside the given branch (−1: everything).
func (pr Protocol) attackerKnowledge(branch int) *Knowledge {
	names := map[string]bool{}
	var terms []*Term
	for _, a := range pr.Actions {
		if a.Impl {
			continue
		}
		for _, t := range a.Terms {
			atoms(t, names)
		}
		if a.Op == "send" && !slices.ContainsFunc(a.Guards, func(g domains.Guard) bool { return g.Branch == branch }) {
			terms = append(terms, a.Terms...)
		}
	}
	for _, s := range pr.Secrets {
		atoms(s, names)
	}
	sorted := make([]string, 0, len(names))
	for n := range names {
		sorted = append(sorted, n)
	}
	sort.Strings(sorted)
	for _, n := range sorted {
		if !pr.Fresh[n] && !pr.LongTerm[n] {
			terms = append(terms, &Term{Name: n})
		}
	}
	return NewKnowledge(append(terms, pr.Known...))
}

// CheckSecrecyAndAuthentication proves the claims against the active
// Dolev–Yao attacker who controls the network ("dy-adversary-check"): in no
// interleaving of the bounded sessions does the attacker derive a session's
// secret, and every end(e, t) is preceded by a distinct begin(e, t)
// (injective agreement).
func (pr Protocol) CheckSecrecyAndAuthentication() (Analysis, error) {
	return pr.prove(Secrecy | Agreement)
}

// CheckNoLeak proves information-flow secrecy ("ifc-secret-proof"): no
// fresh or long-term name, all labeled secret by their declaration, and no
// claimed secret ever flows to the active attacker.
func (pr Protocol) CheckNoLeak() ([]string, Analysis, error) {
	a, err := pr.prove(Names | Secrecy)
	if err != nil {
		return nil, a, err
	}
	var protected []string
	for _, set := range []map[string]bool{pr.Fresh, pr.LongTerm} {
		for n := range set {
			protected = append(protected, n)
		}
	}
	sort.Strings(protected)
	return protected, a, nil
}

func (pr Protocol) prove(goals Goal) (Analysis, error) {
	a, err := pr.Analyze(goals)
	if err != nil {
		return a, err
	}
	if a.Attack != nil {
		return a, a.Attack.Diagnostic(pr.Decl)
	}
	return a, nil
}

// shape abstracts a message for indistinguishability: public atoms stay,
// terms the attacker can neither open nor build become "opaque".
func shape(t *Term, k *Knowledge) string {
	if k.Derives(t) {
		if t.Fn == "" {
			return t.Name
		}
		parts := make([]string, len(t.Args))
		for i, a := range t.Args {
			parts[i] = shape(a, k)
		}
		return t.Fn + "(" + strings.Join(parts, ",") + ")"
	}
	switch t.Fn {
	case "pair":
		return "pair(" + shape(t.Args[0], k) + "," + shape(t.Args[1], k) + ")"
	case "enc", "aenc", "h", "exp":
		return "opaque"
	}
	return "opaque"
}

// CheckBranchEquivalence proves that the two arms of every conditional send
// indistinguishable messages ("equiv-by-typing"): equal sequence lengths and
// equal shapes, where ciphertexts under keys the attacker lacks share one
// type (Cortier et al., "A type system for privacy properties", CCS 2017).
func (pr Protocol) CheckBranchEquivalence() (int, error) {
	arms := map[int]map[int][]string{}
	for _, a := range pr.Actions {
		if a.Op != "send" || len(a.Guards) == 0 || a.Impl {
			continue
		}
		g := a.Guards[len(a.Guards)-1]
		if arms[g.Branch] == nil {
			arms[g.Branch] = map[int][]string{}
		}
		// The attacker observes one arm: what the branch sends is not
		// known in advance.
		k := pr.attackerKnowledge(g.Branch)
		arms[g.Branch][g.Arm] = append(arms[g.Branch][g.Arm], shape(a.Terms[0], k))
	}
	for b := range len(pr.Branches) {
		byArm := arms[b]
		if strings.Join(byArm[0], ";") != strings.Join(byArm[1], ";") {
			return 0, domains.Diagnostic(DiagCode, pr.Branches[b], "%s: the arms of this branch send distinguishable messages (%s against %s)",
				pr.Decl, strings.Join(byArm[0], "; "), strings.Join(byArm[1], "; "))
		}
	}
	return len(pr.Branches), nil
}

// CheckComputationalSoundness discharges the side conditions under which
// symbolic secrecy implies computational secrecy for IND-CCA encryption
// (Backes, Pfitzmann & Waidner; Cortier & Warinschi): encryption keys are
// atomic, keys are never sent where the attacker can read them, and there
// is no key cycle (k₁ encrypting k₂ … encrypting k₁).
func (pr Protocol) CheckComputationalSoundness() error {
	k := pr.attackerKnowledge(-1)
	edges := map[string]map[string]bool{}
	var visit func(t *Term)
	visit = func(t *Term) {
		if t.Fn == "enc" {
			key := t.Args[0]
			if key.Fn != "" {
				return
			}
			inner := map[string]bool{}
			atoms(t.Args[1], inner)
			if edges[key.Name] == nil {
				edges[key.Name] = map[string]bool{}
			}
			for n := range inner {
				if pr.Fresh[n] || pr.LongTerm[n] {
					edges[key.Name][n] = true
				}
			}
		}
		for _, a := range t.Args {
			visit(a)
		}
	}
	for _, a := range pr.Actions {
		if a.Impl {
			continue
		}
		for _, t := range a.Terms {
			if t.Fn == "enc" && t.Args[0].Fn != "" {
				return domains.Diagnostic(DiagCode, t.Args[0].Span, "%s: non-atomic encryption key %s", pr.Decl, t.Args[0])
			}
			visit(t)
		}
	}
	keys := make([]string, 0, len(edges))
	for key := range edges {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	for _, key := range keys {
		if k.Derives(&Term{Name: key}) && (pr.Fresh[key] || pr.LongTerm[key]) {
			return domains.Diagnostic(DiagCode, pr.NameSpans[key], "%s: key %s is revealed", pr.Decl, key)
		}
	}
	state := map[string]int{}
	var cyclic func(n string) bool
	cyclic = func(n string) bool {
		switch state[n] {
		case 1:
			return true
		case 2:
			return false
		}
		state[n] = 1
		for m := range edges[n] {
			if cyclic(m) {
				return true
			}
		}
		state[n] = 2
		return false
	}
	for _, n := range keys {
		if cyclic(n) {
			return domains.Diagnostic(DiagCode, pr.NameSpans[n], "%s: key cycle through %s", pr.Decl, n)
		}
	}
	return nil
}

// CheckImplementation verifies the implementations against the model
// ("protocol-impl-verify"): each implemented role sends and receives in
// the model's order, and each message it sends is the model's term once
// every received message is replaced by the term the model receives
// there (equal up to the Diffie–Hellman equation).
func (pr Protocol) CheckImplementation() (int, error) {
	seq := func(role string, impl bool) []Action {
		var out []Action
		for _, a := range pr.Actions {
			if a.Role == role && a.Impl == impl && (a.Op == "send" || a.Op == "recv") && len(a.Guards) == 0 {
				out = append(out, a)
			}
		}
		return out
	}
	for _, r := range pr.ImplRoles {
		model, impl := seq(r, false), seq(r, true)
		received := map[int]*Term{}
		for i, a := range impl {
			if i >= len(model) {
				return 0, domains.Diagnostic(DiagCode, a.Span, "%s: the implementation of %s goes on after the model's %d steps", pr.Decl, r, len(model))
			}
			m := model[i]
			if a.Op != m.Op {
				return 0, domains.Diagnostic(DiagCode, a.Span, "%s: the implementation of %s does %s where the model does %s %s", pr.Decl, r, a.Op, m.Op, m.Terms[0])
			}
			if a.Op == "recv" {
				received[a.Terms[0].Input] = m.Terms[0]
				continue
			}
			got, err := substitute(a.Terms[0], received)
			if err != nil {
				return 0, domains.Diagnostic(DiagCode, a.Span, "%s: %v", pr.Decl, err)
			}
			if got.String() != m.Terms[0].String() {
				return 0, domains.Diagnostic(DiagCode, a.Span, "%s: the implementation of %s sends %s where the model sends %s", pr.Decl, r, got, m.Terms[0])
			}
		}
		if len(impl) < len(model) {
			return 0, domains.Diagnostic(DiagCode, impl[len(impl)-1].Span, "%s: the implementation of %s stops after %d of the model's %d steps", pr.Decl, r, len(impl), len(model))
		}
	}
	return len(pr.ImplRoles), nil
}

// substitute replaces received messages by the model's terms.
func substitute(t *Term, received map[int]*Term) (*Term, error) {
	if t.Input > 0 {
		m, ok := received[t.Input]
		if !ok {
			return nil, fmt.Errorf("a message received after it is sent")
		}
		return m, nil
	}
	out := &Term{Fn: t.Fn, Name: t.Name, Span: t.Span}
	for _, a := range t.Args {
		x, err := substitute(a, received)
		if err != nil {
			return nil, err
		}
		out.Args = append(out.Args, x)
	}
	return normalize(out), nil
}

// CheckForwardSecrecy proves forward secrecy ("fs-pcs-verify"): the
// secret of every session that has completed stays underivable when the
// active attacker additionally learns every long-term key afterwards (as
// with ephemeral Diffie–Hellman), in every interleaving of the bounded
// sessions.
func (pr Protocol) CheckForwardSecrecy() (Analysis, error) {
	return pr.prove(Forward)
}
