package syntax

import (
	"strings"

	"hilang/internal/ir"
)

// Rights is a set of the authorities a capability grants.
type Rights uint8

const (
	RightRead  Rights = 1 << iota // R
	RightWrite                    // W
	RightExec                     // X
	AllRights  = RightRead | RightWrite | RightExec
)

// String spells a rights set `R|W|X`, or `0` for none.
func (r Rights) String() string {
	if r == 0 {
		return "0"
	}
	var parts []string
	for _, x := range [...]struct {
		bit  Rights
		name string
	}{{RightRead, "R"}, {RightWrite, "W"}, {RightExec, "X"}} {
		if r&x.bit != 0 {
			parts = append(parts, x.name)
		}
	}
	return strings.Join(parts, "|")
}

// CapRoles are the deny-capability roles of a capability (Pony's
// reference capabilities): iso and trn are unique, ref, val, box and tag
// may be aliased.
var CapRoles = []string{"iso", "trn", "ref", "val", "box", "tag"}

// CapType is `cap<Resource(Index…), Rights, Role>`. Rights and Role are
// optional: Rights is AllRights and Role "" (ref) when they are not
// written.
type CapType struct {
	Resource  string
	Index     []TypeExpr
	Rights    Rights
	HasRights bool
	Role      string
}

// parseCapType parses the capability type at `cap`:
//
//	'cap' '<' QIDENT ('(' type (',' type)* ')')? (',' rights)? (',' role)? '>'
//	rights ::= '0' | right ('|' right)*      right ::= 'R' | 'W' | 'X'
//	role   ::= 'iso' | 'trn' | 'ref' | 'val' | 'box' | 'tag'
func (p *parser) parseCapType() (*TypeExpr, error) {
	start := p.pos
	p.advance() // cap
	if err := p.expectText("<"); err != nil {
		return nil, err
	}
	resource, err := p.parseName("capability resource")
	if err != nil {
		return nil, err
	}
	c := &CapType{Resource: resource, Rights: AllRights}
	if p.atSym("(") {
		p.advance()
		for {
			arg, err := p.parseType()
			if err != nil {
				return nil, err
			}
			c.Index = append(c.Index, *arg)
			if !p.atSym(",") {
				break
			}
			p.advance()
		}
		if err := p.expectText(")"); err != nil {
			return nil, err
		}
	}
	if p.atSym(",") && startsRights(p.toks, p.pos+1) {
		p.advance()
		if c.Rights, err = p.parseRights(); err != nil {
			return nil, err
		}
		c.HasRights = true
	}
	if p.atSym(",") {
		p.advance()
		role := p.cur()
		if role.Kind != TokIdent || !isCapRole(role.Text) {
			return nil, p.fail("capability rights (R|W|X or 0)", "capability role ("+strings.Join(CapRoles, ", ")+")")
		}
		c.Role = p.advance().Text
	}
	if err := p.expectText(">"); err != nil {
		return nil, err
	}
	return &TypeExpr{Kind: TypeCap, Cap: c, Span: p.spanFrom(start)}, nil
}

func startsRights(toks []lexeme, i int) bool {
	t := tokenAt(toks, i)
	return t.Kind == TokInt && t.Text == "0" || t.Kind == TokIdent && rightOf(t.Text) != 0
}

func rightOf(name string) Rights {
	switch name {
	case "R":
		return RightRead
	case "W":
		return RightWrite
	case "X":
		return RightExec
	}
	return 0
}

func isCapRole(name string) bool {
	for _, r := range CapRoles {
		if r == name {
			return true
		}
	}
	return false
}

func (p *parser) parseRights() (Rights, error) {
	if p.cur().Kind == TokInt && p.cur().Text == "0" {
		p.advance()
		return 0, nil
	}
	var out Rights
	for {
		t := p.cur()
		bit := Rights(0)
		if t.Kind == TokIdent {
			bit = rightOf(t.Text)
		}
		if bit == 0 || out&bit != 0 {
			return 0, p.fail("a right R, W or X not already listed")
		}
		p.advance()
		out |= bit
		if !p.atSym("|") {
			return out, nil
		}
		p.advance()
	}
}

func formatCap(c *CapType) string {
	var b strings.Builder
	b.WriteString("cap<" + c.Resource)
	if len(c.Index) > 0 {
		parts := make([]string, len(c.Index))
		for i := range c.Index {
			parts[i] = formatType(&c.Index[i])
		}
		b.WriteString("(" + strings.Join(parts, ", ") + ")")
	}
	if c.HasRights {
		b.WriteString(", " + c.Rights.String())
	}
	if c.Role != "" {
		b.WriteString(", " + c.Role)
	}
	b.WriteString(">")
	return b.String()
}

// SessionKind enumerates the forms of a local session type.
type SessionKind uint8

const (
	SessEnd    SessionKind = iota // end
	SessSend                      // p!A.S
	SessRecv                      // p?A.S
	SessSelect                    // p⊕{l:S, …}: internal choice
	SessOffer                     // p&{l:S, …}: external choice
	SessRec                       // μX.S
	SessVar                       // X
)

// SessionType is a local session type. Peer names the role on the other
// side of a communication (required when the protocol has more than two
// roles, optional otherwise); Payload is the type a message carries.
type SessionType struct {
	Kind     SessionKind
	Peer     string
	Payload  *TypeExpr
	Next     *SessionType // the continuation of a send or receive, the body of μ
	Branches []SessionBranch
	Name     string // the μ binder or the recursion variable
	Span     ir.Span
}

// SessionBranch is one labelled branch of a choice.
type SessionBranch struct {
	Label string
	Body  *SessionType
	Span  ir.Span
}

// parseSessionType parses
//
//	S ::= 'end' | peer? '!' type_atom '.' S | peer? '?' type_atom '.' S
//	    | peer? '⊕' '{' IDENT ':' S (',' IDENT ':' S)* '}'
//	    | peer? '&' '{' IDENT ':' S (',' IDENT ':' S)* '}'
//	    | 'μ' IDENT '.' S | IDENT | '(' S ')'
//	peer ::= IDENT
func (p *parser) parseSessionType() (*SessionType, error) {
	start := p.pos
	t := p.cur()
	switch {
	case t.Kind == TokSymbol && t.Text == "(":
		p.advance()
		s, err := p.parseSessionType()
		if err != nil {
			return nil, err
		}
		return s, p.expectText(")")
	case t.Kind == TokIdent && t.Text == "end":
		p.advance()
		return &SessionType{Kind: SessEnd, Span: p.spanFrom(start)}, nil
	case t.Kind == TokIdent && strings.HasPrefix(t.Text, "μ"):
		p.advance()
		name := strings.TrimPrefix(t.Text, "μ")
		if name == "" {
			var err error
			if name, err = p.parseName("recursion variable"); err != nil {
				return nil, err
			}
		}
		if err := p.expectText("."); err != nil {
			return nil, err
		}
		body, err := p.parseSessionType()
		if err != nil {
			return nil, err
		}
		return &SessionType{Kind: SessRec, Name: name, Next: body, Span: p.spanFrom(start)}, nil
	case t.Kind == TokSymbol && isSessionAction(t.Text):
		return p.parseSessionAction(start, "")
	case t.Kind == TokIdent && tokenAt(p.toks, p.pos+1).Kind == TokSymbol && isSessionAction(tokenAt(p.toks, p.pos+1).Text):
		peer := p.advance().Text
		return p.parseSessionAction(start, peer)
	case t.Kind == TokIdent && strings.IndexAny(t.Text, "!?") > 0:
		// Identifiers may contain ! and ?, so `b!Int` is one token: the
		// peer, the direction and (when it follows at once) the payload.
		i := strings.IndexAny(t.Text, "!?")
		p.advance()
		var payload *TypeExpr
		if rest := t.Text[i+1:]; rest != "" {
			payload = &TypeExpr{Kind: TypeName, Name: rest, Span: p.spanFrom(start)}
		}
		return p.parseMessage(start, t.Text[:i], t.Text[i:i+1], payload)
	case t.Kind == TokIdent:
		p.advance()
		return &SessionType{Kind: SessVar, Name: t.Text, Span: p.spanFrom(start)}, nil
	}
	return nil, p.fail("session type (end, !A.S, ?A.S, ⊕{…}, &{…}, μX.S or X)")
}

func isSessionAction(s string) bool {
	return s == "!" || s == "?" || s == "⊕" || s == "&"
}

func (p *parser) parseSessionAction(start int, peer string) (*SessionType, error) {
	op := p.advance().Text
	if op == "!" || op == "?" {
		return p.parseMessage(start, peer, op, nil)
	}
	kind := SessSelect
	if op == "&" {
		kind = SessOffer
	}
	if err := p.expectText("{"); err != nil {
		return nil, err
	}
	out := &SessionType{Kind: kind, Peer: peer}
	for {
		p.skipNewlinesOnly()
		bstart := p.pos
		label, err := p.parseName("branch label")
		if err != nil {
			return nil, err
		}
		if err := p.expectText(":"); err != nil {
			return nil, err
		}
		body, err := p.parseSessionType()
		if err != nil {
			return nil, err
		}
		out.Branches = append(out.Branches, SessionBranch{Label: label, Body: body, Span: p.spanFrom(bstart)})
		p.skipNewlinesOnly()
		if !p.atSym(",") {
			break
		}
		p.advance()
	}
	if err := p.expectText("}"); err != nil {
		return nil, err
	}
	out.Span = p.spanFrom(start)
	return out, nil
}

// FormatSession prints a session type in the notation parseSessionType
// reads.
func FormatSession(s *SessionType) string {
	switch s.Kind {
	case SessSend, SessRecv:
		op := "!"
		if s.Kind == SessRecv {
			op = "?"
		}
		return s.Peer + op + formatType(s.Payload) + "." + FormatSession(s.Next)
	case SessSelect, SessOffer:
		op := "⊕"
		if s.Kind == SessOffer {
			op = "&"
		}
		parts := make([]string, len(s.Branches))
		for i, b := range s.Branches {
			parts[i] = b.Label + ": " + FormatSession(b.Body)
		}
		return s.Peer + op + "{" + strings.Join(parts, ", ") + "}"
	case SessRec:
		return "μ" + s.Name + "." + FormatSession(s.Next)
	case SessVar:
		return s.Name
	}
	return "end"
}

// parseMessage parses the rest of a send or receive `p!A.S` / `p?A.S`
// after its direction (and its payload, when the lexer joined it to the
// peer).
func (p *parser) parseMessage(start int, peer, op string, payload *TypeExpr) (*SessionType, error) {
	if payload == nil {
		var err error
		if payload, err = p.parseTypeAtom(); err != nil {
			return nil, err
		}
	}
	if err := p.expectText("."); err != nil {
		return nil, err
	}
	next, err := p.parseSessionType()
	if err != nil {
		return nil, err
	}
	kind := SessSend
	if op == "?" {
		kind = SessRecv
	}
	return &SessionType{Kind: kind, Peer: peer, Payload: payload, Next: next, Span: p.spanFrom(start)}, nil
}
