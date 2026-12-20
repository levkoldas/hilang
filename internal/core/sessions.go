package core

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Session types (spec §2.7): a protocol declares its roles, each with a
// local session type
//
//	S ::= end | p!A.S | p?A.S | p⊕{l:S, …} | p&{l:S, …} | μX.S | X
//
// where p names the peer role (implicit when the protocol has two roles)
// and A is a type. Recursion is equi-recursive: μX.S is its unfolding, a
// state is a session node with μ and variables unfolded, and the finitely
// many states of a role form a graph.
//
// A protocol is checked by exploring the synchronous product of its roles
// (multiparty compatibility, Deniélou & Yoshida, "Multiparty
// Compatibility in Communicating Automata", ICALP 2013): a send matches a
// receive of its peer with the same payload type, a selection matches an
// offer of exactly the same labels, every reachable configuration in
// which some role has not ended can step (progress), and no role waits on
// or sends to a role that has ended (no orphan messages). For two roles
// this is duality up to unfolding: dual(!A.S) = ?A.dual(S), dual(⊕{l:S}) =
// &{l:dual(S)}.
//
// Session fidelity is checked per function (checkSessionUse): the state
// of each endpoint is threaded through the body in evaluation order,
// conditionals and match arms must leave every endpoint in the same
// state, a selection continues in the selected branch, an offer's label
// must be matched at once with one arm per label, and each endpoint ends
// at end or is handed on (to a callee, a data structure or the result)
// in the state its type `sess r` describes: the start of role r.

type sessKind uint8

const (
	sessEnd sessKind = iota
	sessSend
	sessRecv
	sessSelect
	sessOffer
	sessRec
	sessVar
)

type sessionType struct {
	Kind     sessKind
	Peer     string
	Payload  *Term
	Next     *sessionType // continuation of a send or receive; body of μ
	Branches []sessBranch
	Name     string       // μ binder or variable
	binder   *sessionType // a variable's μ
	Span     ir.Span
}

type sessBranch struct {
	Label string
	Next  *sessionType
}

// protocolRole is one role of a protocol declaration.
type protocolRole struct {
	Protocol string
	Role     string
	Roles    []string // all roles of the protocol, in declaration order
	Type     *sessionType
}

func (r *protocolRole) start() *sessionType { return r.Type.unfold() }

// unfold skips μ binders and follows variables to their μ body: the state
// a session type denotes. Contractiveness (checkSessionProtocol) makes it
// terminate.
func (s *sessionType) unfold() *sessionType {
	for s != nil {
		switch s.Kind {
		case sessRec:
			s = s.Next
		case sessVar:
			s = s.binder.Next
		default:
			return s
		}
	}
	return s
}

func (s *sessionType) String() string {
	switch s.Kind {
	case sessSend, sessRecv:
		op := "!"
		if s.Kind == sessRecv {
			op = "?"
		}
		return s.Peer + op + s.Payload.String() + "." + s.Next.String()
	case sessSelect, sessOffer:
		op := "⊕"
		if s.Kind == sessOffer {
			op = "&"
		}
		parts := make([]string, len(s.Branches))
		for i, b := range s.Branches {
			parts[i] = b.Label + ": " + b.Next.String()
		}
		return s.Peer + op + "{" + strings.Join(parts, ", ") + "}"
	case sessRec:
		return "μ" + s.Name + "." + s.Next.String()
	case sessVar:
		return s.Name
	}
	return "end"
}

func (s *sessionType) branch(label string) *sessionType {
	for _, b := range s.Branches {
		if b.Label == label {
			return b.Next
		}
	}
	return nil
}

func (s *sessionType) labels() string {
	out := make([]string, len(s.Branches))
	for i, b := range s.Branches {
		out[i] = b.Label
	}
	return strings.Join(out, ", ")
}

// elabSession elaborates a protocol field's session type; the payload
// types are elaborated as types and recursion variables resolved to
// their binders.
func (e *elaborator) elabSession(s *syntax.SessionType, k *kenv, scope map[string]*sessionType) (*sessionType, error) {
	out := &sessionType{Peer: s.Peer, Span: s.Span}
	var err error
	switch s.Kind {
	case syntax.SessEnd:
		out.Kind = sessEnd
	case syntax.SessSend, syntax.SessRecv:
		out.Kind = sessSend
		if s.Kind == syntax.SessRecv {
			out.Kind = sessRecv
		}
		if out.Payload, err = e.elabType(s.Payload, k, map[string]bool{}); err != nil {
			return nil, err
		}
		if out.Next, err = e.elabSession(s.Next, k, scope); err != nil {
			return nil, err
		}
	case syntax.SessSelect, syntax.SessOffer:
		out.Kind = sessSelect
		if s.Kind == syntax.SessOffer {
			out.Kind = sessOffer
		}
		for _, b := range s.Branches {
			next, err := e.elabSession(b.Body, k, scope)
			if err != nil {
				return nil, err
			}
			out.Branches = append(out.Branches, sessBranch{Label: b.Label, Next: next})
		}
	case syntax.SessRec:
		out.Kind, out.Name = sessRec, s.Name
		inner := make(map[string]*sessionType, len(scope)+1)
		for n, b := range scope {
			inner[n] = b
		}
		inner[s.Name] = out
		if out.Next, err = e.elabSession(s.Next, k, inner); err != nil {
			return nil, err
		}
	case syntax.SessVar:
		out.Kind, out.Name, out.binder = sessVar, s.Name, scope[s.Name]
		if out.binder == nil {
			return nil, typeError(s.Span, "unbound recursion variable %s in a session type", s.Name)
		}
	}
	return out, nil
}

// sessionTerm encodes a session type as a CORE term (a protocol field's
// type): a KSess node whose Text is the operator, Name the peer (the
// binder or variable for μ and X), Args the payload and continuation and
// Binds the labelled branches. An endpoint type `sess r` is a KSess node
// with an empty Text.
func sessionTerm(s *sessionType) *Term {
	t := &Term{Kind: KSess, Name: s.Peer, Span: s.Span}
	switch s.Kind {
	case sessEnd:
		t.Text = "end"
	case sessSend, sessRecv:
		t.Text = "!"
		if s.Kind == sessRecv {
			t.Text = "?"
		}
		t.Args = []*Term{s.Payload, sessionTerm(s.Next)}
	case sessSelect, sessOffer:
		t.Text = "⊕"
		if s.Kind == sessOffer {
			t.Text = "&"
		}
		for _, b := range s.Branches {
			t.Binds = append(t.Binds, &Binding{Name: b.Label, Type: sessionTerm(b.Next), Span: s.Span})
		}
	case sessRec:
		t.Text, t.Name, t.Args = "μ", s.Name, []*Term{sessionTerm(s.Next)}
	case sessVar:
		t.Text, t.Name = "var", s.Name
	}
	return t
}

// sessionFromTerm decodes sessionTerm's encoding.
func sessionFromTerm(t *Term, scope map[string]*sessionType) (*sessionType, error) {
	if t == nil || t.Kind != KSess {
		return nil, fmt.Errorf("core: %s is not a session type", t)
	}
	out := &sessionType{Peer: t.Name, Span: t.Span}
	var err error
	switch t.Text {
	case "end":
		out.Kind, out.Peer = sessEnd, ""
	case "!", "?":
		out.Kind = sessSend
		if t.Text == "?" {
			out.Kind = sessRecv
		}
		if len(t.Args) != 2 || t.Args[0] == nil {
			return nil, typeError(t.Span, "malformed session %s", t.Text)
		}
		out.Payload = t.Args[0]
		if out.Next, err = sessionFromTerm(t.Args[1], scope); err != nil {
			return nil, err
		}
	case "⊕", "&":
		out.Kind = sessSelect
		if t.Text == "&" {
			out.Kind = sessOffer
		}
		for _, b := range t.Binds {
			next, err := sessionFromTerm(b.Type, scope)
			if err != nil {
				return nil, err
			}
			out.Branches = append(out.Branches, sessBranch{Label: b.Name, Next: next})
		}
	case "μ":
		if len(t.Args) != 1 {
			return nil, typeError(t.Span, "malformed session μ%s", t.Name)
		}
		out.Kind, out.Peer, out.Name = sessRec, "", t.Name
		inner := make(map[string]*sessionType, len(scope)+1)
		for n, b := range scope {
			inner[n] = b
		}
		inner[t.Name] = out
		if out.Next, err = sessionFromTerm(t.Args[0], inner); err != nil {
			return nil, err
		}
	case "var":
		out.Kind, out.Peer, out.Name, out.binder = sessVar, "", t.Name, scope[t.Name]
		if out.binder == nil {
			return nil, typeError(t.Span, "unbound recursion variable %s in a session type", t.Name)
		}
	default:
		// Not t itself: Term.String renders a session through this decoder.
		return nil, typeError(t.Span, "%q is not a session type constructor", t.Text)
	}
	return out, nil
}

// protocolRoles decodes a protocol declaration's roles.
func protocolRoles(d *Decl) ([]*protocolRole, error) {
	names := make([]string, len(d.Fields))
	for i, f := range d.Fields {
		names[i] = f.Name
	}
	out := make([]*protocolRole, len(d.Fields))
	for i, f := range d.Fields {
		s, err := sessionFromTerm(f.Type, nil)
		if err != nil {
			return nil, typeError(f.Span, "role %s: %v", f.Name, err)
		}
		out[i] = &protocolRole{Protocol: d.Name, Role: f.Name, Roles: names, Type: s}
	}
	return out, nil
}

// registerProtocols records the roles of every protocol in md by role
// name; a role name two protocols declare is ambiguous (lookupRole).
func registerProtocols(md ModuleData) map[string][]*protocolRole {
	out := map[string][]*protocolRole{}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "protocol" {
			continue
		}
		roles, err := protocolRoles(d)
		if err != nil {
			continue // checkSessionProtocol reports it
		}
		for _, r := range roles {
			out[r.Role] = append(out[r.Role], r)
		}
	}
	return out
}

func lookupRole(k *kenv, ty *Term, span ir.Span) (*protocolRole, error) {
	ty = unwrapComputation(ty)
	roles := k.protocols.At(ty.Name)
	switch len(roles) {
	case 0:
		return nil, typeError(span, "sess %s: no protocol declares the role %s", ty.Name, ty.Name)
	case 1:
		return roles[0], nil
	}
	ps := make([]string, len(roles))
	for i, r := range roles {
		ps[i] = r.Protocol
	}
	return nil, typeError(span, "sess %s: the role is declared by several protocols (%s)", ty.Name, strings.Join(ps, ", "))
}

// isEndpointType reports whether ty is an endpoint type `sess r`.
func isEndpointType(ty *Term) bool {
	ty = unwrapComputation(ty)
	return ty != nil && ty.Kind == KSess && ty.Text == ""
}

// checkSessionProtocol validates a protocol declaration: at least two
// roles; every role's session type is closed and contractive, its
// payloads are types, its choices have distinct labels and its peers are
// other roles of the protocol (named on every action when there are more
// than two roles); and the roles are compatible.
func checkSessionProtocol(k *kenv, d *Decl) error {
	if d.Kind != "protocol" {
		return nil
	}
	roles, err := protocolRoles(d)
	if err != nil {
		return err
	}
	if len(roles) < 2 {
		return typeError(d.Span, "protocol %s declares %d role(s); a session needs at least two", d.Name, len(roles))
	}
	seen := map[string]bool{}
	for i, r := range roles {
		if seen[r.Role] {
			return typeError(d.Fields[i].Span, "protocol %s declares the role %s twice", d.Name, r.Role)
		}
		seen[r.Role] = true
	}
	for i, r := range roles {
		if err := wellFormedSession(k, r, r.Type, d.Fields[i].Span); err != nil {
			return err
		}
	}
	return checkCompatible(k, d, roles)
}

func wellFormedSession(k *kenv, r *protocolRole, s *sessionType, span ir.Span) error {
	at := s.Span
	if at == (ir.Span{}) {
		at = span
	}
	switch s.Kind {
	case sessSend, sessRecv, sessSelect, sessOffer:
		if _, err := peerOf(r, s, at); err != nil {
			return err
		}
	}
	switch s.Kind {
	case sessSend, sessRecv:
		if err := checkType(k, s.Payload); err != nil {
			return typeError(at, "role %s: the payload %s is not a type: %v", r.Role, s.Payload, err)
		}
		return wellFormedSession(k, r, s.Next, span)
	case sessSelect, sessOffer:
		if len(s.Branches) == 0 {
			return typeError(at, "role %s: a choice needs at least one label", r.Role)
		}
		labels := map[string]bool{}
		for _, b := range s.Branches {
			if labels[b.Label] {
				return typeError(at, "role %s: the label %s occurs twice in %s", r.Role, b.Label, s)
			}
			labels[b.Label] = true
			if err := wellFormedSession(k, r, b.Next, span); err != nil {
				return err
			}
		}
	case sessRec:
		if !contractive(s) {
			return typeError(at, "role %s: the recursion %s is unguarded (μ%s must perform an action before %s)", r.Role, s, s.Name, s.Name)
		}
		return wellFormedSession(k, r, s.Next, span)
	}
	return nil
}

// contractive reports whether unfolding μ reaches an action.
func contractive(s *sessionType) bool {
	seen := map[*sessionType]bool{}
	for s.Kind == sessRec || s.Kind == sessVar {
		m := s
		if s.Kind == sessVar {
			m = s.binder
		}
		if seen[m] {
			return false
		}
		seen[m] = true
		s = m.Next
	}
	return true
}

// peerOf is the role an action communicates with.
func peerOf(r *protocolRole, s *sessionType, at ir.Span) (string, error) {
	if s.Peer == "" {
		if len(r.Roles) != 2 {
			return "", typeError(at, "role %s: %s must name its peer (protocol %s has %d roles)", r.Role, s, r.Protocol, len(r.Roles))
		}
		if r.Roles[0] == r.Role {
			return r.Roles[1], nil
		}
		return r.Roles[0], nil
	}
	if s.Peer == r.Role {
		return "", typeError(at, "role %s communicates with itself in %s", r.Role, s)
	}
	for _, n := range r.Roles {
		if n == s.Peer {
			return n, nil
		}
	}
	return "", typeError(at, "role %s: %s is not a role of protocol %s", r.Role, s.Peer, r.Protocol)
}

// checkCompatible explores the synchronous product of the roles.
func checkCompatible(k *kenv, d *Decl, roles []*protocolRole) error {
	index := map[string]int{}
	for i, r := range roles {
		index[r.Role] = i
	}
	ids := map[*sessionType]int{}
	key := func(c []*sessionType) string {
		var b strings.Builder
		for _, s := range c {
			id, ok := ids[s]
			if !ok {
				id = len(ids)
				ids[s] = id
			}
			b.WriteString(strconv.Itoa(id))
			b.WriteByte(',')
		}
		return b.String()
	}
	binary := len(roles) == 2
	fail := func(format string, args ...any) error {
		msg := fmt.Sprintf(format, args...)
		if binary {
			return typeError(d.Span, "session endpoints %s and %s of protocol %s are not dual: %s", roles[0].Role, roles[1].Role, d.Name, msg)
		}
		return typeError(d.Span, "protocol %s: %s", d.Name, msg)
	}
	start := make([]*sessionType, len(roles))
	for i, r := range roles {
		start[i] = r.start()
	}
	seen := map[string]bool{key(start): true}
	queue := [][]*sessionType{start}
	for len(queue) > 0 {
		c := queue[0]
		queue = queue[1:]
		var next [][]*sessionType
		ended := true
		for i, s := range c {
			if s.Kind == sessEnd {
				continue
			}
			ended = false
			p, _ := peerOf(roles[i], s, d.Span)
			j := index[p]
			t := c[j]
			if t.Kind == sessEnd {
				return fail("%s is in state %s, but %s has ended (orphan message)", roles[i].Role, s, p)
			}
			if s.Kind != sessSend && s.Kind != sessSelect {
				continue // the matching send or selection drives the step
			}
			if q, _ := peerOf(roles[j], t, d.Span); q != roles[i].Role {
				continue // the peer is busy with another role
			}
			step := func(si, tj *sessionType) {
				n := append([]*sessionType(nil), c...)
				n[i], n[j] = si.unfold(), tj.unfold()
				next = append(next, n)
			}
			switch {
			case s.Kind == sessSend && t.Kind == sessRecv:
				if !defEqIn(k, s.Payload, t.Payload) {
					return fail("%s sends %s where %s receives %s", roles[i].Role, s.Payload, p, t.Payload)
				}
				step(s.Next, t.Next)
			case s.Kind == sessSelect && t.Kind == sessOffer:
				for _, b := range s.Branches {
					if t.branch(b.Label) == nil {
						return fail("%s selects %s, which %s does not offer (it offers %s)", roles[i].Role, b.Label, p, t.labels())
					}
				}
				for _, b := range t.Branches {
					if s.branch(b.Label) == nil {
						return fail("%s offers %s, which %s never selects (labels must be exhaustive)", p, b.Label, roles[i].Role)
					}
				}
				for _, b := range s.Branches {
					step(b.Next, t.branch(b.Label))
				}
			default:
				return fail("%s is in state %s while %s is in state %s", roles[i].Role, s, p, t)
			}
		}
		if ended {
			continue
		}
		if len(next) == 0 {
			parts := make([]string, len(c))
			for i, s := range c {
				parts[i] = roles[i].Role + " in " + s.String()
			}
			return fail("deadlock with %s", strings.Join(parts, ", "))
		}
		for _, n := range next {
			if kk := key(n); !seen[kk] {
				seen[kk] = true
				queue = append(queue, n)
			}
		}
	}
	return nil
}

// endpoint is the session state of a channel endpoint variable; state nil
// means the endpoint has been handed on.
type endpoint struct {
	role  *protocolRole
	state *sessionType
}

func (ep *endpoint) done() bool { return ep.state == nil || ep.state.Kind == sessEnd }

type sessState map[string]*endpoint

func (s sessState) clone() sessState {
	out := make(sessState, len(s))
	for n, ep := range s {
		c := *ep
		out[n] = &c
	}
	return out
}

// sessWalker checks one declaration's session fidelity.
type sessWalker struct {
	defs *track.Table[*Decl]
}

// checkSessionUse checks that every session endpoint in d is used
// according to its protocol (see the comment at the top of this file).
func checkSessionUse(k *kenv, d *Decl) error {
	if d.Body == nil || !usesSessions(d) {
		return nil
	}
	w := &sessWalker{defs: k.defs}
	kk := k
	st := sessState{}
	for _, b := range d.Params {
		kk = kk.bind(b.Name, b.Type, b.Mult)
		if isEndpointType(b.Type) {
			r, err := lookupRole(k, b.Type, d.Span)
			if err != nil {
				return err
			}
			st[b.Name] = &endpoint{role: r, state: r.start()}
		}
	}
	out, diverged, err := w.walk(d.Body, kk, st)
	if err != nil || diverged {
		return err
	}
	return w.closeScope(out, d.Params, d.Span)
}

// usesSessions reports whether d mentions an endpoint type: a parameter,
// a binder or an ascription of one, or a channel builtin.
func usesSessions(d *Decl) bool {
	for _, b := range d.Params {
		if isEndpointType(b.Type) {
			return true
		}
	}
	found := false
	var visit func(t *Term)
	visit = func(t *Term) {
		if t == nil || found {
			return
		}
		switch {
		case t.Kind == KSess && t.Text == "":
			found = true
		case t.Kind == KVar && (t.Name == "channel_new" || t.Name == "channel_peer"):
			found = true
		}
		for _, b := range t.Binds {
			visit(b.Type)
		}
		for _, a := range t.Args {
			visit(a)
		}
		for _, c := range t.Cases {
			visit(c.Body)
		}
	}
	visit(d.Body)
	return found
}

// closeScope requires the endpoints bound by binds to have ended or been
// handed on.
func (w *sessWalker) closeScope(st sessState, binds []*Binding, span ir.Span) error {
	for _, b := range binds {
		if ep, ok := st[b.Name]; ok && !ep.done() {
			return typeError(span, "session endpoint %s ends in state %s, not end (orphan messages)", b.Name, ep.state)
		}
	}
	return nil
}

// handOn moves an endpoint out of the walker's control: to a callee, a
// data structure or the result. Its type `sess r` promises the start of
// role r, so it must be there (or have ended).
func (w *sessWalker) handOn(st sessState, name string, span ir.Span) error {
	ep := st[name]
	if ep.state == nil {
		return typeError(span, "session endpoint %s is used after it was handed on", name)
	}
	if ep.state.Kind != sessEnd && ep.state != ep.role.start() {
		return typeError(span, "session endpoint %s is handed on in state %s, but its type sess %s promises %s", name, ep.state, ep.role.Role, ep.role.start())
	}
	ep.state = nil
	return nil
}

// walk threads the endpoint states through t in evaluation order. It
// returns the state after t and whether t never returns (a throw).
func (w *sessWalker) walk(t *Term, k *kenv, st sessState) (sessState, bool, error) {
	if t == nil {
		return st, false, nil
	}
	switch t.Kind {
	case KVar:
		if _, ok := st[t.Name]; ok {
			return st, false, w.handOn(st, t.Name, t.Span)
		}
		return st, false, nil
	case KLit, KUnit, KType, KProp, KSProp, KPi, KSigma, KCon, KRefine, KCap, KSess, KGrade, KRow, KSum,
		KComputation, KGradeAnn, KMult, KProof, KAssume:
		return st, false, nil
	case KPerform:
		if ep := w.sessionOp(t, k, st); ep != nil {
			return w.perform(t, k, st, ep)
		}
		st, div, err := w.walkSeq(t.Args, k, st)
		return st, div || t.Name == "throw", err
	case KApp:
		peer, err := w.checkChannelBuiltin(t, k, st)
		if err != nil || peer {
			// channel_peer's endpoint argument stays with the caller.
			return st, false, err
		}
		return w.walkSeq(t.Args, k, st)
	case KCast:
		if len(t.Args) == 0 {
			break
		}
		return w.walk(t.Args[0], k, st)
	case KLet:
		if len(t.Binds) == 0 || len(t.Args) < 2 {
			break
		}
		return w.walkLet(t, k, st)
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		st, div, err := w.walk(t.Args[0], k, st)
		if err != nil || div {
			return st, div, err
		}
		a, da, err := w.walk(t.Args[1], k, st.clone())
		if err != nil {
			return nil, false, err
		}
		b, db, err := w.walk(t.Args[2], k, st.clone())
		if err != nil {
			return nil, false, err
		}
		return w.merge(t.Span, []sessState{a, b}, []bool{da, db})
	case KMatch:
		if len(t.Args) == 0 {
			break
		}
		if ep := w.sessionOp(t.Args[0], k, st); ep != nil && ep.state != nil && ep.state.Kind == sessOffer {
			return w.offer(t.Args[0], t, k, st, ep)
		}
		st, div, err := w.walk(t.Args[0], k, st)
		if err != nil || div {
			return st, div, err
		}
		return w.arms(t, k, st, nil)
	case KLam:
		return st, false, w.closure(t, k, st)
	case KDrop:
		if len(t.Args) == 1 && t.Args[0].Kind == KVar {
			if _, ok := st[t.Args[0].Name]; ok {
				return nil, false, typeError(t.Span, "session endpoint %s cannot be dropped", t.Args[0].Name)
			}
		}
	}
	inner := k
	for _, b := range t.Binds {
		if b.Type != nil && b.Name != "" {
			inner = inner.bind(b.Name, b.Type, b.Mult)
		}
	}
	st, div, err := w.walkSeq(t.Args, inner, st)
	if err != nil || div {
		return st, div, err
	}
	for _, c := range t.Cases {
		if st, div, err = w.walk(c.Body, inner, st); err != nil || div {
			return st, div, err
		}
	}
	return st, false, nil
}

func (w *sessWalker) walkSeq(ts []*Term, k *kenv, st sessState) (sessState, bool, error) {
	for _, a := range ts {
		var div bool
		var err error
		if st, div, err = w.walk(a, k, st); err != nil || div {
			return st, div, err
		}
	}
	return st, false, nil
}

// sessionOp is the endpoint a session operation acts on: its first
// argument, when that is an endpoint variable and the operation does not
// itself take an endpoint there (inferPerform's rule).
func (w *sessWalker) sessionOp(t *Term, k *kenv, st sessState) *endpoint {
	if t.Kind != KPerform || len(t.Args) == 0 || t.Args[0].Kind != KVar {
		return nil
	}
	ep := st[t.Args[0].Name]
	if ep == nil {
		return nil
	}
	if op := findOperation(k.effects, effectLabelName(t.Name)); op != nil {
		ty := instantiateEffect(op.Type, t.Binds)
		for {
			b, rest, ok := piHead(ty)
			if !ok || !b.Implicit {
				break
			}
			ty = rest
		}
		if b, _, ok := piHead(ty); ok && isSessionType(b.Type) {
			return nil
		}
	}
	return ep
}

// perform checks a send, receive or selection against the endpoint's
// state and advances it. An offer is only valid as a match scrutinee.
func (w *sessWalker) perform(t *Term, k *kenv, st sessState, ep *endpoint) (sessState, bool, error) {
	name := t.Args[0].Name
	payloads := t.Args[1:]
	st, div, err := w.walkSeq(payloads, k, st)
	if err != nil || div {
		return st, div, err
	}
	ep = st[name]
	s := ep.state
	if ep.done() {
		if s == nil {
			return nil, false, typeError(t.Span, "%s on session endpoint %s after it was handed on", t.Name, name)
		}
		return nil, false, typeError(t.Span, "%s on session endpoint %s, whose session has ended", t.Name, name)
	}
	switch s.Kind {
	case sessSend:
		if len(payloads) != 1 {
			return nil, false, typeError(t.Span, "%s(%s) receives, but %s's state %s sends", t.Name, name, name, s)
		}
		at, err := infer(k, payloads[0])
		if err != nil {
			return nil, false, err
		}
		if !subsumes(k, at, s.Payload) {
			return nil, false, typeError(t.Span, "%s sends %s on %s, whose state %s sends %s", t.Name, unwrapComputation(at), name, s, s.Payload)
		}
		ep.state = s.Next.unfold()
	case sessRecv:
		if len(payloads) != 0 {
			return nil, false, typeError(t.Span, "%s sends on %s, whose state %s receives", t.Name, name, s)
		}
		rt, err := infer(k, t)
		if err != nil {
			return nil, false, err
		}
		if !subsumes(k, s.Payload, rt) {
			return nil, false, typeError(t.Span, "%s returns %s, but %s's state %s receives %s", t.Name, unwrapComputation(rt), name, s, s.Payload)
		}
		ep.state = s.Next.unfold()
	case sessSelect:
		label, ok := w.label(payloads, k)
		if !ok {
			return nil, false, typeError(t.Span, "%s on %s must select one of the labels %s of its state %s", t.Name, name, s.labels(), s)
		}
		next := s.branch(label)
		if next == nil {
			return nil, false, typeError(t.Span, "%s selects %s on %s, whose state %s offers the labels %s", t.Name, label, name, s, s.labels())
		}
		ep.state = next.unfold()
	case sessOffer:
		return nil, false, typeError(t.Span, "%s receives the label of %s's choice %s; match on it at once (one arm per label)", t.Name, name, s)
	}
	return st, false, nil
}

// label reads a selection's label: a nullary constructor.
func (w *sessWalker) label(payloads []*Term, k *kenv) (string, bool) {
	if len(payloads) != 1 || payloads[0].Kind != KVar || k.ctorInfo.At(payloads[0].Name) == nil {
		return "", false
	}
	name := payloads[0].Name
	if i := strings.LastIndexAny(name, ".:"); i >= 0 {
		name = name[i+1:]
	}
	return name, true
}

// offer checks `match perform op(c) with arms` in an offer state: one
// arm per offered label, each continuing in that label's branch.
func (w *sessWalker) offer(op, m *Term, k *kenv, st sessState, ep *endpoint) (sessState, bool, error) {
	name := op.Args[0].Name
	if len(op.Args) != 1 {
		return nil, false, typeError(op.Span, "%s sends on %s, whose state %s offers a choice", op.Name, name, ep.state)
	}
	return w.arms(m, k, st, &offerArms{name: name, state: ep.state})
}

type offerArms struct {
	name  string
	state *sessionType
}

func (w *sessWalker) arms(m *Term, k *kenv, st sessState, off *offerArms) (sessState, bool, error) {
	scrutTy, err := infer(k, m.Args[0])
	if err != nil {
		return nil, false, err
	}
	var outs []sessState
	var divs []bool
	covered := map[string]bool{}
	for _, c := range m.Cases {
		arm := st.clone()
		if off != nil {
			p := c.Pattern
			if p == nil || p.Kind != PatCtor || len(p.Args) != 0 {
				return nil, false, typeError(c.Span, "an arm on the choice of %s must name one of its labels %s", off.name, off.state.labels())
			}
			label := p.Name
			if i := strings.LastIndexAny(label, ".:"); i >= 0 {
				label = label[i+1:]
			}
			next := off.state.branch(label)
			if next == nil {
				return nil, false, typeError(c.Span, "%s is not a label of %s's choice %s", label, off.name, off.state)
			}
			if covered[label] {
				return nil, false, typeError(c.Span, "label %s of %s's choice is matched twice", label, off.name)
			}
			covered[label] = true
			arm[off.name].state = next.unfold()
		}
		inner, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), m.Args[0])
		if err != nil {
			return nil, false, err
		}
		if absurd {
			continue
		}
		var bound []*Binding
		for n := range patternNames(c.Pattern) {
			if b, ok := inner.lookup(n); ok && isEndpointType(b.Type) {
				r, err := lookupRole(k, b.Type, c.Span)
				if err != nil {
					return nil, false, err
				}
				arm[n] = &endpoint{role: r, state: r.start()}
				bound = append(bound, &Binding{Name: n})
			} else {
				delete(arm, n)
			}
		}
		out, div, err := w.walk(c.Body, inner, arm)
		if err != nil {
			return nil, false, err
		}
		if !div {
			if err := w.closeScope(out, bound, c.Span); err != nil {
				return nil, false, err
			}
			for _, b := range bound {
				delete(out, b.Name)
			}
		}
		outs, divs = append(outs, out), append(divs, div)
	}
	if off != nil {
		for _, b := range off.state.Branches {
			if !covered[b.Label] {
				return nil, false, typeError(m.Span, "the match on %s's choice %s has no arm for the label %s", off.name, off.state, b.Label)
			}
		}
	}
	return w.merge(m.Span, outs, divs)
}

// merge joins the states after the branches of a conditional or match:
// every branch that returns must leave each endpoint in the same state.
func (w *sessWalker) merge(span ir.Span, outs []sessState, divs []bool) (sessState, bool, error) {
	var first sessState
	for i, out := range outs {
		if divs[i] {
			continue
		}
		if first == nil {
			first = out
			continue
		}
		names := make([]string, 0, len(first))
		for n := range first {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range names {
			a, b := first[n], out[n]
			if b == nil {
				continue
			}
			if a.done() && b.done() {
				if b.state == nil {
					a.state = nil // handed on in some branch
				}
				continue
			}
			if a.state != b.state {
				return nil, false, typeError(span, "session endpoint %s is in state %s after one branch and %s after another (branches must agree)", n, stateText(a), stateText(b))
			}
		}
	}
	if first == nil {
		return outs[0], true, nil
	}
	return first, false, nil
}

func stateText(ep *endpoint) string {
	if ep.state == nil {
		return "handed on"
	}
	return ep.state.String()
}

// walkLet binds an endpoint the let creates (a value of type sess r: a new
// channel endpoint at the start of r) or renames (`let d = c`), and
// requires it to end or be handed on in the let's body.
func (w *sessWalker) walkLet(t *Term, k *kenv, st sessState) (sessState, bool, error) {
	b, value, body := t.Binds[0], t.Args[0], t.Args[1]
	if ep := w.sessionOp(value, k, st); ep != nil && ep.state != nil && ep.state.Kind == sessOffer {
		// let l = perform op(c) in match l with arms
		if body.Kind != KMatch || len(body.Args) == 0 || body.Args[0].Kind != KVar || body.Args[0].Name != b.Name {
			return nil, false, typeError(value.Span, "%s receives the label of %s's choice %s; match on it at once (one arm per label)", value.Name, value.Args[0].Name, ep.state)
		}
		inner, err := bindLet(k, t)
		if err != nil {
			return nil, false, err
		}
		return w.offer(value, body, inner, st, ep)
	}
	var alias *endpoint
	if value.Kind == KVar {
		if ep, ok := st[value.Name]; ok {
			if ep.state == nil {
				return nil, false, typeError(value.Span, "session endpoint %s is used after it was handed on", value.Name)
			}
			moved := *ep
			alias = &moved
			ep.state = nil
		}
	}
	if alias == nil {
		var div bool
		var err error
		if st, div, err = w.walk(value, k, st); err != nil || div {
			return st, div, err
		}
	}
	inner, err := bindLet(k, t)
	if err != nil {
		return nil, false, err
	}
	bt, _ := inner.lookup(b.Name)
	saved, had := st[b.Name]
	switch {
	case alias != nil:
		st[b.Name] = alias
	case isEndpointType(bt.Type):
		r, err := lookupRole(k, bt.Type, t.Span)
		if err != nil {
			return nil, false, err
		}
		st[b.Name] = &endpoint{role: r, state: r.start()}
	default:
		delete(st, b.Name)
	}
	out, div, err := w.walk(body, inner, st)
	if err != nil || div {
		return out, div, err
	}
	if err := w.closeScope(out, []*Binding{b}, t.Span); err != nil {
		return nil, false, err
	}
	delete(out, b.Name)
	if had {
		out[b.Name] = saved
	}
	return out, false, nil
}

// closure rejects a λ that captures an endpoint (it could run any number
// of times) and checks the endpoints it takes as parameters.
func (w *sessWalker) closure(t *Term, k *kenv, st sessState) error {
	free := map[string]bool{}
	freeNames(t, free)
	for n, ep := range st {
		if free[n] && ep.state != nil {
			return typeError(t.Span, "session endpoint %s is captured by a closure", n)
		}
	}
	if len(t.Args) == 0 {
		return nil
	}
	inner := k
	own := sessState{}
	for _, b := range t.Binds {
		inner = inner.bind(b.Name, b.Type, b.Mult)
		if isEndpointType(b.Type) {
			r, err := lookupRole(k, b.Type, t.Span)
			if err != nil {
				return err
			}
			own[b.Name] = &endpoint{role: r, state: r.start()}
		}
	}
	out, div, err := w.walk(t.Args[0], inner, own)
	if err != nil || div {
		return err
	}
	return w.closeScope(out, t.Binds, t.Span)
}

// checkChannelBuiltin types the channel builtins: channel_new S n makes
// an endpoint, so S must be an endpoint type, and channel_peer S T c is
// the other endpoint of c's binary protocol, taken before c is used (c
// stays with the caller: peer reports a channel_peer).
func (w *sessWalker) checkChannelBuiltin(t *Term, k *kenv, st sessState) (peer bool, err error) {
	if len(t.Args) == 0 || t.Args[0].Kind != KVar || w.defs.At(t.Args[0].Name) != nil {
		return false, nil
	}
	if _, local := k.lookup(t.Args[0].Name); local {
		return false, nil
	}
	switch t.Args[0].Name {
	case "channel_new":
		if len(t.Args) != 3 || !isEndpointType(t.Args[1]) {
			return false, typeError(t.Span, "channel_new makes a session endpoint; its type must be sess r (ascribe it: channel_new n as sess r)")
		}
		_, err := lookupRole(k, t.Args[1], t.Span)
		return false, err
	case "channel_peer":
		if len(t.Args) != 4 || !isEndpointType(t.Args[1]) || !isEndpointType(t.Args[2]) {
			return false, typeError(t.Span, "channel_peer takes a session endpoint to the endpoint of the other role (sess r)")
		}
		other, err := lookupRole(k, t.Args[2], t.Span)
		if err != nil {
			return false, err
		}
		c := t.Args[3]
		if c.Kind != KVar || st[c.Name] == nil {
			return false, typeError(t.Span, "channel_peer needs a session endpoint variable")
		}
		ep := st[c.Name]
		if len(ep.role.Roles) != 2 || other.Protocol != ep.role.Protocol || other.Role == ep.role.Role {
			return false, typeError(t.Span, "channel_peer %s: sess %s is not the other role of %s's binary protocol %s", c.Name, other.Role, c.Name, ep.role.Protocol)
		}
		if ep.state != ep.role.start() {
			return false, typeError(t.Span, "channel_peer %s: the peer must be taken before %s is used (its state is %s)", c.Name, c.Name, stateText(ep))
		}
		return true, nil
	}
	return false, nil
}
