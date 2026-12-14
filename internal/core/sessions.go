package core

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"
)

type sessKind uint8

const (
	sessEnd sessKind = iota
	sessSend
	sessRecv
	sessChoice
	sessOffer
	sessMu
	sessVar
)

type sessionType struct {
	Kind     sessKind
	Name     string
	Type     string
	Next     *sessionType
	Branches map[string]*sessionType
}

// parseSession parses S ::= !T.S | ?T.S | ⊕{l:S} | &{l:S} | end | μX.S | X.
func parseSession(text string) (*sessionType, error) {
	p := &sessionParser{src: strings.TrimSpace(text)}
	p.next()
	s, err := p.session()
	if err != nil {
		return nil, err
	}
	if p.tok != "" {
		return nil, fmt.Errorf("core: trailing session input %q", p.tok)
	}
	return s, nil
}

type sessionParser struct {
	src string
	pos int
	tok string
}

func (p *sessionParser) next() {
	p.tok = ""
	for p.pos < len(p.src) && (p.src[p.pos] == ' ' || p.src[p.pos] == '\t') {
		p.pos++
	}
	if p.pos >= len(p.src) {
		return
	}
	r, size := utf8.DecodeRuneInString(p.src[p.pos:])
	switch r {
	case '!', '?', '.', '{', '}', ',', ':', '⊕', '&', 'μ', ';':
		p.tok = p.src[p.pos : p.pos+size]
		p.pos += size
	default:
		start := p.pos
		for p.pos < len(p.src) {
			r, n := utf8.DecodeRuneInString(p.src[p.pos:])
			if strings.ContainsRune("!?.{},:⊕&μ; ", r) {
				break
			}
			p.pos += n
		}
		if p.pos == start {
			p.pos += size
		}
		p.tok = p.src[start:p.pos]
	}
}

func (p *sessionParser) session() (*sessionType, error) {
	switch p.tok {
	case "end":
		p.next()
		return &sessionType{Kind: sessEnd}, nil
	case "!", "?":
		kind := sessSend
		if p.tok == "?" {
			kind = sessRecv
		}
		p.next()
		typ := p.tok
		p.next()
		if p.tok != "." {
			return nil, errors.New("core: expected '.' after session payload")
		}
		p.next()
		next, err := p.session()
		if err != nil {
			return nil, err
		}
		return &sessionType{Kind: kind, Type: typ, Next: next}, nil
	case "⊕", "&":
		kind := sessChoice
		if p.tok == "&" {
			kind = sessOffer
		}
		p.next()
		if p.tok != "{" {
			return nil, errors.New("core: expected '{' after branch operator")
		}
		p.next()
		out := &sessionType{Kind: kind, Branches: map[string]*sessionType{}}
		for p.tok != "" && p.tok != "}" {
			label := p.tok
			p.next()
			if p.tok != ":" {
				return nil, fmt.Errorf("core: expected ':' after branch label %s", label)
			}
			p.next()
			branch, err := p.session()
			if err != nil {
				return nil, err
			}
			if _, ok := out.Branches[label]; ok {
				return nil, fmt.Errorf("core: duplicate session label %s", label)
			}
			out.Branches[label] = branch
			if p.tok == "," {
				p.next()
			}
		}
		if p.tok != "}" {
			return nil, errors.New("core: unclosed session branch set")
		}
		p.next()
		return out, nil
	case "μ":
		p.next()
		name := p.tok
		p.next()
		if p.tok != "." {
			return nil, errors.New("core: expected '.' after recursion binder")
		}
		p.next()
		body, err := p.session()
		if err != nil {
			return nil, err
		}
		return &sessionType{Kind: sessMu, Name: name, Next: body}, nil
	default:
		name := p.tok
		if name == "" {
			return nil, errors.New("core: empty session type")
		}
		p.next()
		return &sessionType{Kind: sessVar, Name: name}, nil
	}
}

func dualSession(s *sessionType) (*sessionType, error) {
	if s == nil {
		return nil, errors.New("core: nil session type")
	}
	switch s.Kind {
	case sessEnd:
		return &sessionType{Kind: sessEnd}, nil
	case sessSend:
		next, err := dualSession(s.Next)
		if err != nil {
			return nil, err
		}
		return &sessionType{Kind: sessRecv, Type: s.Type, Next: next}, nil
	case sessRecv:
		next, err := dualSession(s.Next)
		if err != nil {
			return nil, err
		}
		return &sessionType{Kind: sessSend, Type: s.Type, Next: next}, nil
	case sessChoice, sessOffer:
		out := &sessionType{Branches: map[string]*sessionType{}}
		if s.Kind == sessChoice {
			out.Kind = sessOffer
		} else {
			out.Kind = sessChoice
		}
		for name, branch := range s.Branches {
			d, err := dualSession(branch)
			if err != nil {
				return nil, err
			}
			out.Branches[name] = d
		}
		return out, nil
	case sessMu:
		body, err := dualSession(s.Next)
		if err != nil {
			return nil, err
		}
		return &sessionType{Kind: sessMu, Name: s.Name, Next: body}, nil
	case sessVar:
		return &sessionType{Kind: sessVar, Name: s.Name}, nil
	default:
		return nil, errors.New("core: unknown session kind")
	}
}

func (s *sessionType) String() string {
	if s == nil {
		return "end"
	}
	switch s.Kind {
	case sessSend:
		return "!" + s.Type + "." + s.Next.String()
	case sessRecv:
		return "?" + s.Type + "." + s.Next.String()
	case sessChoice, sessOffer:
		op := "⊕"
		if s.Kind == sessOffer {
			op = "&"
		}
		labels := make([]string, 0, len(s.Branches))
		for label := range s.Branches {
			labels = append(labels, label)
		}
		sort.Strings(labels)
		parts := make([]string, 0, len(labels))
		for _, label := range labels {
			parts = append(parts, label+":"+s.Branches[label].String())
		}
		return op + "{" + strings.Join(parts, ", ") + "}"
	case sessMu:
		return "μ" + s.Name + "." + s.Next.String()
	case sessVar:
		return s.Name
	default:
		return "end"
	}
}

// checkSessionProtocol validates a protocol declaration: every endpoint is a
// well-formed session, branch labels are disjoint, and paired endpoints are
// dual (progress and no orphan messages follow from duality for this fragment).
func checkSessionProtocol(d *Decl) error {
	if d.Kind != "protocol" || len(d.Fields) == 0 {
		return nil
	}
	sessions := map[string]*sessionType{}
	for _, f := range d.Fields {
		text := sessionText(f.Type)
		if text == "" {
			text = f.Name
		}
		s, err := parseSession(text)
		if err != nil {
			return typeError(f.Span, "invalid session %s: %v", f.Name, err)
		}
		if err = checkSessionBranches(s, map[string]bool{}); err != nil {
			return typeError(f.Span, "%v", err)
		}
		sessions[f.Name] = s
	}
	if len(sessions) == 2 {
		names := make([]string, 0, len(sessions))
		for n := range sessions {
			names = append(names, n)
		}
		sort.Strings(names)
		dual, err := dualSession(sessions[names[0]])
		if err != nil {
			return err
		}
		if dual.String() != sessions[names[1]].String() {
			return typeError(d.Span, "session endpoints %s and %s are not dual", names[0], names[1])
		}
	}
	return nil
}

func checkSessionBranches(s *sessionType, seen map[string]bool) error {
	if s == nil {
		return nil
	}
	switch s.Kind {
	case sessChoice, sessOffer:
		labels := make([]string, 0, len(s.Branches))
		for label := range s.Branches {
			labels = append(labels, label)
		}
		sort.Strings(labels)
		for _, label := range labels {
			if seen[label] {
				return fmt.Errorf("duplicate session label %s", label)
			}
			seen[label] = true
		}
		for _, branch := range s.Branches {
			if err := checkSessionBranches(branch, copySet(seen)); err != nil {
				return err
			}
		}
	default:
		return checkSessionBranches(s.Next, seen)
	}
	return nil
}

func sessionText(t *Term) string {
	if t == nil {
		return ""
	}
	if t.Name != "" {
		return t.Name
	}
	if t.Kind == KSess {
		for _, a := range t.Args {
			if s := sessionText(a); s != "" {
				return s
			}
		}
	}
	return ""
}

// checkSessionUse checks send/receive operations against the linear session
// state threaded through a function. A channel must reach end or be returned;
// otherwise a message would be orphaned.
func checkSessionUse(d *Decl, protocols map[string]*sessionType) error {
	sessionParams := map[string]*sessionType{}
	for _, b := range d.Params {
		text := sessionText(b.Type)
		if text == "" {
			continue
		}
		if strings.HasPrefix(text, "sess ") {
			text = strings.TrimSpace(strings.TrimPrefix(text, "sess "))
		}
		if s, ok := protocols[text]; ok {
			sessionParams[b.Name] = s
			continue
		}

	}
	if len(sessionParams) == 0 {
		return nil
	}
	states := map[string]*sessionType{}
	for name, s := range sessionParams {
		states[name] = s
	}
	var walk func(*Term) error
	walk = func(t *Term) error {
		if t == nil {
			return nil
		}
		if t.Kind == KPerform {
			label := OperationName(t.Name)
			switch label {
			case "send", "recv", "select", "offer":
				name := ""
				if len(t.Args) > 0 && t.Args[0].Kind == KVar {
					name = t.Args[0].Name
				}
				s, ok := states[name]
				if !ok {
					return typeError(t.Span, "operation %s has no linear session endpoint", label)
				}
				if label == "send" && s.Kind != sessSend {
					return typeError(t.Span, "send in session state %s", s.String())
				}
				if label == "recv" && s.Kind != sessRecv {
					return typeError(t.Span, "receive in session state %s", s.String())
				}
				if (label == "select" && s.Kind != sessChoice) || (label == "offer" && s.Kind != sessOffer) {
					return typeError(t.Span, "%s in session state %s", label, s.String())
				}
				if s.Next != nil {
					states[name] = s.Next
				}
			}
		}
		for _, a := range t.Args {
			if err := walk(a); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(d.Body); err != nil {
		return err
	}
	for name, s := range states {
		if s.Kind != sessEnd && !termMentions(d.Result, name) {
			return typeError(d.Span, "session endpoint %s ends in %s, not end (orphan messages)", name, s.String())
		}
	}
	return nil
}

func termMentions(t *Term, name string) bool {
	if t == nil {
		return false
	}
	if (t.Kind == KVar || t.Kind == KSess) && t.Name == name {
		return true
	}
	for _, a := range t.Args {
		if termMentions(a, name) {
			return true
		}
	}
	return false
}

func copySet(in map[string]bool) map[string]bool {
	out := make(map[string]bool, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}
