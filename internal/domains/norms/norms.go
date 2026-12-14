// Package norms implements the normative multi-agent passes of §29.3
// (institutions in the MOISE/deontic-logic tradition): consistency of
// permissions and obligations, role and mission assignment, obligation
// liveness with sanctions, conflict detection across overlapping roles,
// and lowering of sanctions to HILANG code.
//
// Programs perform the operations of the std::norms effect Institutional:
// `establish` with a typed Institution and `does` with the acts of agents.
package norms

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the institution passes.
const DiagCode = "domain-norms"

type Obligation struct {
	Role, Action string
	Deadline     int64
	Span         ir.Span
}

type Act struct {
	Agent, Action string
	Time          int64
	Span          ir.Span
}

type Institution struct {
	Decl        string
	Span        ir.Span // the institution
	Roles       map[string]bool
	Plays       map[string][]string
	PlaySpan    map[[2]string]ir.Span
	Missions    map[string]string
	MissionSpan map[string]ir.Span
	Permit      map[[2]string]ir.Span
	Forbid      map[[2]string]ir.Span
	Obligations []Obligation
	Priority    map[[2]string]bool
	Acts        []Act
	Sanctions   map[[2]string]string
}

// Extract reads every declaration's institution and acts.
func Extract(v *domains.View) ([]Institution, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Institution
	for _, t := range v.Traces {
		in := Institution{Decl: t.Decl, Roles: map[string]bool{}, Plays: map[string][]string{}, PlaySpan: map[[2]string]ir.Span{},
			Missions: map[string]string{}, MissionSpan: map[string]ir.Span{}, Permit: map[[2]string]ir.Span{}, Forbid: map[[2]string]ir.Span{},
			Priority: map[[2]string]bool{}, Sanctions: map[[2]string]string{}}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) != 1 {
				continue
			}
			x := ev.Values[0]
			switch ev.Op {
			case "establish":
				if err := in.read(r, x, ev.Span); err != nil {
					return nil, err
				}
			case "does":
				a := Act{Span: x.Span}
				var err error
				if a.Agent, err = r.StrField(x, "agent", ev.Span); err != nil {
					return nil, err
				}
				if a.Action, err = r.StrField(x, "action", ev.Span); err != nil {
					return nil, err
				}
				if a.Time, err = r.IntField(x, "at", ev.Span); err != nil {
					return nil, err
				}
				in.Acts = append(in.Acts, a)
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, in)
		}
	}
	return out, nil
}

// spanOf is a value's span, or at when it has none.
func spanOf(x domains.Value, at ir.Span) ir.Span {
	if x.Span != (ir.Span{}) {
		return x.Span
	}
	return at
}

func (in *Institution) read(r typed.Reader, x domains.Value, at ir.Span) error {
	in.Span = spanOf(x, at)
	list := func(field string) ([]domains.Value, error) {
		f, err := r.Field(x, field, at)
		if err != nil {
			return nil, err
		}
		return r.List(f, at, field)
	}
	roles, err := list("roles")
	if err != nil {
		return err
	}
	for _, rv := range roles {
		name, err := r.Str(rv, at, "a role")
		if err != nil {
			return err
		}
		in.Roles[name] = true
	}
	agents, err := list("agents")
	if err != nil {
		return err
	}
	for _, a := range agents {
		agent, err := r.StrField(a, "agent", at)
		if err != nil {
			return err
		}
		role, err := r.StrField(a, "role", at)
		if err != nil {
			return err
		}
		in.Plays[agent] = append(in.Plays[agent], role)
		in.PlaySpan[[2]string{agent, role}] = spanOf(a, at)
	}
	missions, err := list("missions")
	if err != nil {
		return err
	}
	for _, m := range missions {
		name, err := r.StrField(m, "name", at)
		if err != nil {
			return err
		}
		if in.Missions[name], err = r.StrField(m, "role", at); err != nil {
			return err
		}
		in.MissionSpan[name] = spanOf(m, at)
	}
	norms, err := list("norms")
	if err != nil {
		return err
	}
	for _, n := range norms {
		role, err := r.StrField(n, "role", at)
		if err != nil {
			return err
		}
		action, err := r.StrField(n, "action", at)
		if err != nil {
			return err
		}
		m, err := r.Field(n, "modality", at)
		if err != nil {
			return err
		}
		key, span := [2]string{role, action}, spanOf(n, at)
		switch typed.Ctor(m) {
		case "May":
			in.Permit[key] = span
		case "MustNot":
			in.Forbid[key] = span
		case "Must":
			d, err := r.Int(m.Fields[0], span, "the deadline")
			if err != nil {
				return err
			}
			in.Obligations = append(in.Obligations, Obligation{Role: role, Action: action, Deadline: d, Span: span})
		default:
			return domains.Diagnostic(DiagCode, span, "a norm needs a modality, found %s", m)
		}
	}
	prec, err := list("precedence")
	if err != nil {
		return err
	}
	for _, p := range prec {
		over, err := r.StrField(p, "over", at)
		if err != nil {
			return err
		}
		under, err := r.StrField(p, "under", at)
		if err != nil {
			return err
		}
		in.Priority[[2]string{over, under}] = true
	}
	sanctions, err := list("sanctions")
	if err != nil {
		return err
	}
	for _, sv := range sanctions {
		role, err := r.StrField(sv, "role", at)
		if err != nil {
			return err
		}
		action, err := r.StrField(sv, "action", at)
		if err != nil {
			return err
		}
		if in.Sanctions[[2]string{role, action}], err = r.StrField(sv, "penalty", at); err != nil {
			return err
		}
	}
	return nil
}

// CheckConsistency proves the norms of each role consistent
// ("deontic-consistency"): roles are declared, nothing is both permitted
// and forbidden, and nothing obliged is forbidden (the D axiom of standard
// deontic logic, O a → ¬F a).
func (in Institution) CheckConsistency() (int, error) {
	check := func(r string, span ir.Span) error {
		if !in.Roles[r] {
			return domains.Diagnostic(DiagCode, span, "%s: undeclared role %s", in.Decl, r)
		}
		return nil
	}
	for _, k := range sortedKeys(in.Permit) {
		if err := check(k[0], in.Permit[k]); err != nil {
			return 0, err
		}
		if span, ok := in.Forbid[k]; ok {
			return 0, domains.Diagnostic(DiagCode, span, "%s: %s is both permitted and forbidden to %s", in.Decl, k[0], k[1])
		}
	}
	for _, k := range sortedKeys(in.Forbid) {
		if err := check(k[0], in.Forbid[k]); err != nil {
			return 0, err
		}
	}
	for _, o := range in.Obligations {
		if err := check(o.Role, o.Span); err != nil {
			return 0, err
		}
		if _, ok := in.Forbid[[2]string{o.Role, o.Action}]; ok {
			return 0, domains.Diagnostic(DiagCode, o.Span, "%s: %s is obliged to %s but forbidden to", in.Decl, o.Role, o.Action)
		}
	}
	return len(in.Permit) + len(in.Forbid) + len(in.Obligations), nil
}

func sortedKeys(m map[[2]string]ir.Span) [][2]string {
	keys := make([][2]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i][0]+"\x00"+keys[i][1] < keys[j][0]+"\x00"+keys[j][1] })
	return keys
}

// CheckMissions verifies role-based mission assignment ("role-mission-
// check"): agents only play declared roles, and every mission's role is
// played by some agent.
func (in Institution) CheckMissions() (map[string][]string, error) {
	players := map[string][]string{}
	for _, a := range sortedAgents(in.Plays) {
		for _, r := range in.Plays[a] {
			if !in.Roles[r] {
				return nil, domains.Diagnostic(DiagCode, in.PlaySpan[[2]string{a, r}], "%s: %s plays undeclared role %s", in.Decl, a, r)
			}
			players[r] = append(players[r], a)
		}
	}
	out := map[string][]string{}
	for m, r := range in.Missions {
		if len(players[r]) == 0 {
			return nil, domains.Diagnostic(DiagCode, in.MissionSpan[m], "%s: mission %s has no agent in role %s", in.Decl, m, r)
		}
		out[m] = players[r]
	}
	return out, nil
}

func sortedAgents(m map[string][]string) []string {
	out := make([]string, 0, len(m))
	for a := range m {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// CheckLiveness proves that every obligation of every agent ends
// fulfilled (the action happens by the deadline) or sanctioned (a sanction
// is declared for it) ("obligation-liveness").
func (in Institution) CheckLiveness() (map[string]string, error) {
	out := map[string]string{}
	for _, a := range sortedAgents(in.Plays) {
		for _, r := range in.Plays[a] {
			for _, o := range in.Obligations {
				if o.Role != r {
					continue
				}
				key := a + ":" + o.Action
				done := false
				for _, x := range in.Acts {
					if x.Agent == a && x.Action == o.Action && x.Time <= o.Deadline {
						done = true
					}
				}
				switch {
				case done:
					out[key] = "fulfilled"
				case in.Sanctions[[2]string{r, o.Action}] != "":
					out[key] = "sanctioned: " + in.Sanctions[[2]string{r, o.Action}]
				default:
					return nil, domains.Diagnostic(DiagCode, o.Span, "%s: %s's obligation as %s to %s by %d is neither fulfilled nor sanctioned", in.Decl, a, r, o.Action, o.Deadline)
				}
			}
		}
	}
	return out, nil
}

// above reports whether role a takes precedence over role b
// (transitively).
func (in Institution) above(a, b string) bool {
	seen := map[string]bool{}
	var walk func(x string) bool
	walk = func(x string) bool {
		if x == b {
			return true
		}
		if seen[x] {
			return false
		}
		seen[x] = true
		for k := range in.Priority {
			if k[0] == x && walk(k[1]) {
				return true
			}
		}
		return false
	}
	return a != b && walk(a)
}

// CheckConflicts detects conflicts among an agent's overlapping roles
// ("norm-conflict-check"): one role obliges or permits what another
// forbids. A conflict is resolved when precedence orders the two roles
// (transitively); an unresolved conflict is rejected at the forbidding
// norm.
func (in Institution) CheckConflicts() ([]string, error) {
	var resolved []string
	for _, a := range sortedAgents(in.Plays) {
		rs := in.Plays[a]
		for _, r1 := range rs {
			for _, r2 := range rs {
				if r1 == r2 {
					continue
				}
				for _, k := range sortedKeys(in.Forbid) {
					if k[0] != r2 {
						continue
					}
					_, required := in.Permit[[2]string{r1, k[1]}]
					for _, o := range in.Obligations {
						required = required || (o.Role == r1 && o.Action == k[1])
					}
					if !required {
						continue
					}
					switch {
					case in.above(r1, r2):
						resolved = append(resolved, fmt.Sprintf("%s: %s over %s on %s", a, r1, r2, k[1]))
					case in.above(r2, r1):
						resolved = append(resolved, fmt.Sprintf("%s: %s over %s on %s", a, r2, r1, k[1]))
					default:
						return nil, domains.Diagnostic(DiagCode, in.Forbid[k], "%s: agent %s: %s requires %s, %s forbids it, and no precedence orders them", in.Decl, a, r1, k[1], r2)
					}
				}
			}
		}
	}
	sort.Strings(resolved)
	return resolved, nil
}

// SanctionSource is the HILANG module of the sanctions ("sanction-lower"):
//
//	decl_penalty (role : String) (action : String) : String   the penalty, "" when none
//	decl_onTime (action : String) (at : Int) : Bool         an act at time meets its obligations' deadlines
//
// so the runtime enforcing the institution decides violations and their
// penalties by calling them.
func (in Institution) SanctionSource() (string, []string) {
	name := typed.Base(in.Decl)
	keys := make([][2]string, 0, len(in.Sanctions))
	for k := range in.Sanctions {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i][0]+"\x00"+keys[i][1] < keys[j][0]+"\x00"+keys[j][1] })
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s_sanctions where\n", name)
	fmt.Fprintf(&b, "  /// The penalty for a role failing its obligation to an action, or the empty string.\n")
	fmt.Fprintf(&b, "  total fn %s_penalty (role : String) (action : String) : String\n    = ", name)
	for _, k := range keys {
		fmt.Fprintf(&b, "if string_eq role %s && string_eq action %s then %s else ",
			strconv.Quote(k[0]), strconv.Quote(k[1]), strconv.Quote(in.Sanctions[k]))
	}
	b.WriteString("\"\"\n")
	fmt.Fprintf(&b, "  /// Whether an act at time at meets the deadline of every obligation to its action.\n")
	fmt.Fprintf(&b, "  total fn %s_onTime (action : String) (at : Int) : Bool\n    = ", name)
	for _, o := range in.Obligations {
		fmt.Fprintf(&b, "if string_eq action %s then at ≤ %d else ", strconv.Quote(o.Action), o.Deadline)
	}
	b.WriteString("true\n")
	return b.String(), []string{name + "_penalty", name + "_onTime"}
}
