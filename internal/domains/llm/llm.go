// Package llm implements the language-model integration passes of §27.3:
// schema satisfiability in difference logic, constrained decoding
// grammars, token and cost grades, prefix KV-cache planning, output
// re-checking with the schema's refinement emitted as a HILANG validator, an
// action shield emitted as HILANG code, and typed prompt templates.
//
// Programs perform the operations of the std::llm effect LLM with typed
// Schema, Template, Guard and Proposal values; prompts, completions and
// generated outputs are the text they exchange with the model.
package llm

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the language-model passes.
const DiagCode = "domain-llm"

type Field struct {
	Name   string
	Kind   string // int, enum, str
	Lo, Hi int64
	Enum   []string
	Max    int // str: at most Max characters; -1 unbounded
}

type Schema struct {
	Name        string
	Fields      []Field
	Constraints [][3]string // a, op, b
	Span        ir.Span
}

// Part is a template part: literal text or a typed hole.
type Part struct {
	Kind string // say, str, int
	Text string // the text, or the hole's name
}

// Output is an object the model generated for a schema.
type Output struct {
	Schema, Text string
	Span         ir.Span
}

// Proposal is a model-proposed action.
type Proposal struct {
	Verb   string
	Amount int64
	Span   ir.Span
}

// Arg binds a template hole.
type Arg struct {
	Name, Kind, Text string
	Int              int64
}

// Fill is a template instantiation.
type Fill struct {
	Template string
	Args     []Arg
	Span     ir.Span
}

type Program struct {
	Decl          string
	Span          ir.Span
	Schemas       map[string]*Schema
	Prompts       map[string]string
	Completions   map[string]string
	Price         int64
	Outputs       []Output
	Shields       map[string]int64
	Proposals     []Proposal
	Templates     map[string][]Part
	TemplateSpans map[string]ir.Span
	Fills         []Fill
}

func spanOf(x domains.Value, at ir.Span) ir.Span {
	if x.Span != (ir.Span{}) {
		return x.Span
	}
	return at
}

func readSchema(r typed.Reader, x domains.Value, at ir.Span) (*Schema, error) {
	sc := &Schema{Span: spanOf(x, at)}
	var err error
	if sc.Name, err = r.StrField(x, "name", at); err != nil {
		return nil, err
	}
	fv, err := r.Field(x, "fields", at)
	if err != nil {
		return nil, err
	}
	fields, err := r.List(fv, at, "fields")
	if err != nil {
		return nil, err
	}
	for _, f := range fields {
		var fd Field
		if fd.Name, err = r.StrField(f, "name", at); err != nil {
			return nil, err
		}
		k, err := r.Field(f, "kind", at)
		if err != nil {
			return nil, err
		}
		switch typed.Ctor(k) {
		case "Bounded":
			fd.Kind = "int"
			if fd.Lo, err = r.Int(k.Fields[0], at, "the lower bound"); err != nil {
				return nil, err
			}
			if fd.Hi, err = r.Int(k.Fields[1], at, "the upper bound"); err != nil {
				return nil, err
			}
		case "Choice":
			fd.Kind = "enum"
			if fd.Enum, err = r.Strs(k.Fields[0], at, "the choices"); err != nil {
				return nil, err
			}
		case "Text":
			fd.Kind = "str"
			n, err := r.Int(k.Fields[0], at, "the text length")
			if err != nil {
				return nil, err
			}
			fd.Max = int(n)
		case "AnyText":
			fd.Kind, fd.Max = "str", -1
		default:
			return nil, domains.Diagnostic(DiagCode, spanOf(k, at), "schema %s: field %s has no kind", sc.Name, fd.Name)
		}
		sc.Fields = append(sc.Fields, fd)
	}
	cv, err := r.Field(x, "constraints", at)
	if err != nil {
		return nil, err
	}
	cs, err := r.List(cv, at, "constraints")
	if err != nil {
		return nil, err
	}
	for _, c := range cs {
		left, err := r.StrField(c, "left", at)
		if err != nil {
			return nil, err
		}
		right, err := r.StrField(c, "right", at)
		if err != nil {
			return nil, err
		}
		rel, err := r.Field(c, "relation", at)
		if err != nil {
			return nil, err
		}
		op := map[string]string{"Below": "<", "AtMost": "<=", "Equal": "="}[typed.Ctor(rel)]
		sc.Constraints = append(sc.Constraints, [3]string{left, op, right})
	}
	return sc, nil
}

// Extract reads every declaration's LLM operations.
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Traces {
		g := Program{Decl: t.Decl, Span: t.Span, Schemas: map[string]*Schema{}, Prompts: map[string]string{}, Completions: map[string]string{},
			Shields: map[string]int64{}, Templates: map[string][]Part{}, TemplateSpans: map[string]ir.Span{}}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) == 0 {
				continue
			}
			x := ev.Values[0]
			second := func(what string) (string, error) {
				if len(ev.Values) != 2 {
					return "", domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes two arguments", t.Decl, ev.Op)
				}
				return r.Str(ev.Values[1], ev.Span, what)
			}
			var err error
			switch ev.Op {
			case "schema":
				sc, err := readSchema(r, x, ev.Span)
				if err != nil {
					return nil, err
				}
				g.Schemas[sc.Name] = sc
			case "prompt", "completion":
				id, err := r.Str(x, ev.Span, "the request id")
				if err != nil {
					return nil, err
				}
				text, err := second("the " + ev.Op)
				if err != nil {
					return nil, err
				}
				if ev.Op == "prompt" {
					g.Prompts[id] = text
				} else {
					g.Completions[id] = text
				}
			case "price":
				if g.Price, err = r.Int(x, ev.Span, "the price"); err != nil {
					return nil, err
				}
			case "output":
				o := Output{Span: ev.Span}
				if o.Schema, err = r.Str(x, ev.Span, "the schema name"); err != nil {
					return nil, err
				}
				if o.Text, err = second("the output"); err != nil {
					return nil, err
				}
				g.Outputs = append(g.Outputs, o)
			case "guard":
				verb, err := r.StrField(x, "verb", ev.Span)
				if err != nil {
					return nil, err
				}
				if g.Shields[verb], err = r.IntField(x, "limit", ev.Span); err != nil {
					return nil, err
				}
			case "propose":
				p := Proposal{Span: spanOf(x, ev.Span)}
				if p.Verb, err = r.StrField(x, "verb", ev.Span); err != nil {
					return nil, err
				}
				if p.Amount, err = r.IntField(x, "amount", ev.Span); err != nil {
					return nil, err
				}
				g.Proposals = append(g.Proposals, p)
			case "template":
				name, err := r.StrField(x, "name", ev.Span)
				if err != nil {
					return nil, err
				}
				pv, err := r.Field(x, "parts", ev.Span)
				if err != nil {
					return nil, err
				}
				parts, err := r.List(pv, ev.Span, "parts")
				if err != nil {
					return nil, err
				}
				var tpl []Part
				for _, p := range parts {
					kind := map[string]string{"Say": "say", "TextHole": "str", "IntHole": "int"}[typed.Ctor(p)]
					if kind == "" || len(p.Fields) != 1 {
						return nil, domains.Diagnostic(DiagCode, spanOf(p, ev.Span), "%s: a template part is Say, TextHole or IntHole", t.Decl)
					}
					text, err := r.Str(p.Fields[0], ev.Span, "the part")
					if err != nil {
						return nil, err
					}
					tpl = append(tpl, Part{Kind: kind, Text: text})
				}
				g.Templates[name], g.TemplateSpans[name] = tpl, spanOf(x, ev.Span)
			case "fill":
				f := Fill{Span: ev.Span}
				if f.Template, err = r.Str(x, ev.Span, "the template name"); err != nil {
					return nil, err
				}
				if len(ev.Values) != 2 {
					continue
				}
				args, err := r.List(ev.Values[1], ev.Span, "the arguments")
				if err != nil {
					return nil, err
				}
				for _, a := range args {
					var arg Arg
					switch typed.Ctor(a) {
					case "TextArg":
						arg.Kind = "str"
						if arg.Text, err = r.Str(a.Fields[1], ev.Span, "the text"); err != nil {
							return nil, err
						}
					case "IntArg":
						arg.Kind = "int"
						if arg.Int, err = r.Int(a.Fields[1], ev.Span, "the integer"); err != nil {
							return nil, err
						}
					default:
						return nil, domains.Diagnostic(DiagCode, spanOf(a, ev.Span), "%s: a template argument is TextArg or IntArg", t.Decl)
					}
					if arg.Name, err = r.Str(a.Fields[0], ev.Span, "the hole name"); err != nil {
						return nil, err
					}
					f.Args = append(f.Args, arg)
				}
				g.Fills = append(g.Fills, f)
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, g)
		}
	}
	return out, nil
}

// CheckSchema detects over- and under-constrained schemas ("llm-schema-
// check"). Integer bounds and the constraints a < b, a ≤ b, a = b form a
// difference-logic problem: x_b − x_a ≥ c edges plus bounds from a
// virtual zero node; it is satisfiable iff the constraint graph has no
// negative cycle (Bellman–Ford, O(V·E)). Empty enums are over-
// constrained; unbounded strings are reported as under-constrained.
func (sc *Schema) CheckSchema() ([]string, error) {
	idx := map[string]int{}
	for _, f := range sc.Fields {
		switch f.Kind {
		case "int":
			if f.Lo > f.Hi {
				return nil, domains.Diagnostic(DiagCode, sc.Span, "schema %s: %s has an empty range", sc.Name, f.Name)
			}
			idx[f.Name] = len(idx) + 1
		case "enum":
			if len(f.Enum) == 0 {
				return nil, domains.Diagnostic(DiagCode, sc.Span, "schema %s: %s has no admissible value", sc.Name, f.Name)
			}
		}
	}
	// Edge u→v with weight w encodes x_v − x_u ≤ w.
	type edge struct {
		u, v int
		w    int64
	}
	var es []edge
	for _, f := range sc.Fields {
		if f.Kind == "int" {
			i := idx[f.Name]
			es = append(es, edge{0, i, f.Hi}, edge{i, 0, -f.Lo})
		}
	}
	for _, c := range sc.Constraints {
		a, okA := idx[c[0]]
		b, okB := idx[c[2]]
		if !okA || !okB {
			return nil, domains.Diagnostic(DiagCode, sc.Span, "schema %s: the constraint %s %s %s is not between integer fields", sc.Name, c[0], c[1], c[2])
		}
		switch c[1] {
		case "<":
			es = append(es, edge{b, a, -1})
		case "<=":
			es = append(es, edge{b, a, 0})
		case "=":
			es = append(es, edge{b, a, 0}, edge{a, b, 0})
		default:
			return nil, domains.Diagnostic(DiagCode, sc.Span, "schema %s: the constraint %s ? %s has no relation", sc.Name, c[0], c[2])
		}
	}
	n := len(idx) + 1
	dist := make([]int64, n)
	for range n {
		changed := false
		for _, e := range es {
			if dist[e.u]+e.w < dist[e.v] {
				dist[e.v] = dist[e.u] + e.w
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	for _, e := range es {
		if dist[e.u]+e.w < dist[e.v] {
			return nil, domains.Diagnostic(DiagCode, sc.Span, "schema %s is over-constrained: no object satisfies its bounds and constraints", sc.Name)
		}
	}
	var loose []string
	for _, f := range sc.Fields {
		if f.Kind == "str" && f.Max < 0 {
			loose = append(loose, f.Name+": unbounded string")
		}
	}
	return loose, nil
}

// grammar renders the schema as the regular language of its JSON objects
// with fields in declaration order (no whitespace), the constraint used for
// decoding.
func (sc *Schema) grammar() []string {
	var parts []string
	parts = append(parts, "{")
	for i, f := range sc.Fields {
		if i > 0 {
			parts = append(parts, ",")
		}
		parts = append(parts, strconv.Quote(f.Name)+":")
		switch f.Kind {
		case "int":
			parts = append(parts, "<int>")
		case "enum":
			var qs []string
			for _, v := range f.Enum {
				qs = append(qs, strconv.Quote(v))
			}
			parts = append(parts, "("+strings.Join(qs, "|")+")")
		case "str":
			parts = append(parts, "<string>")
		}
	}
	return append(parts, "}")
}

// Mask is a decoding automaton: Allowed returns the characters permitted
// after a prefix (nil when the prefix is outside the language).
type Mask struct{ sc *Schema }

// Allowed computes the next-character mask by simulating the schema's
// grammar on the prefix ("constrained-decode-lower").
func (m Mask) Allowed(prefix string) (map[rune]bool, bool) {
	sc := m.sc
	rs := []rune(prefix)
	pos := 0
	lit := func(s string) (bool, map[rune]bool) {
		for _, c := range s {
			if pos == len(rs) {
				return false, map[rune]bool{c: true}
			}
			if rs[pos] != c {
				return false, nil
			}
			pos++
		}
		return true, nil
	}
	if ok, nx := lit("{"); !ok {
		return nx, nx != nil
	}
	for i, f := range sc.Fields {
		if i > 0 {
			if ok, nx := lit(","); !ok {
				return nx, nx != nil
			}
		}
		if ok, nx := lit(strconv.Quote(f.Name) + ":"); !ok {
			return nx, nx != nil
		}
		switch f.Kind {
		case "int":
			start := pos
			if pos < len(rs) && rs[pos] == '-' {
				pos++
			}
			for pos < len(rs) && unicode.IsDigit(rs[pos]) {
				pos++
			}
			if pos == len(rs) {
				allowed := map[rune]bool{}
				for c := '0'; c <= '9'; c++ {
					allowed[c] = true
				}
				if pos == start {
					allowed['-'] = true
				} else if !(pos == start+1 && rs[start] == '-') {
					if i+1 < len(sc.Fields) {
						allowed[','] = true
					} else {
						allowed['}'] = true
					}
				}
				return allowed, true
			}
			if pos == start {
				return nil, false
			}
		case "enum":
			matched := false
			save := pos
			var nexts map[rune]bool
			for _, v := range f.Enum {
				pos = save
				ok, nx := lit(strconv.Quote(v))
				if ok {
					matched = true
					break
				}
				if nx != nil {
					if nexts == nil {
						nexts = map[rune]bool{}
					}
					for c := range nx {
						nexts[c] = true
					}
				}
			}
			if !matched {
				return nexts, nexts != nil
			}
		case "str":
			if ok, nx := lit("\""); !ok {
				return nx, nx != nil
			}
			n := 0
			for pos < len(rs) && rs[pos] != '"' {
				if rs[pos] == '\\' {
					return nil, false // escapes are not generated by the decoder
				}
				n += utf8.RuneLen(rs[pos])
				pos++
			}
			if pos == len(rs) {
				if f.Max >= 0 && n >= f.Max {
					return map[rune]bool{'"': true}, true
				}
				return map[rune]bool{'"': true, '*': true}, true // '*' stands for any non-quote character
			}
			if f.Max >= 0 && n > f.Max {
				return nil, false
			}
			pos++
		}
	}
	ok, nx := lit("}")
	if !ok {
		return nx, nx != nil
	}
	if pos != len(rs) {
		return nil, false
	}
	return map[rune]bool{}, true
}

// Decoder returns the mask and the grammar.
func (sc *Schema) Decoder() (Mask, []string) { return Mask{sc}, sc.grammar() }

// Witness builds the smallest member of the schema's language: lower
// bounds (shifted to satisfy the difference constraints), first enum
// values, empty strings.
func (sc *Schema) Witness() string {
	var b strings.Builder
	b.WriteString("{")
	vals := map[string]int64{}
	for _, f := range sc.Fields {
		if f.Kind == "int" {
			vals[f.Name] = max(f.Lo, min(0, f.Hi))
		}
	}
	for range len(sc.Constraints) + 1 {
		for _, c := range sc.Constraints {
			switch c[1] {
			case "<":
				vals[c[2]] = max(vals[c[2]], vals[c[0]]+1)
			case "<=", "=":
				vals[c[2]] = max(vals[c[2]], vals[c[0]])
				if c[1] == "=" {
					vals[c[0]] = vals[c[2]]
				}
			}
		}
	}
	for i, f := range sc.Fields {
		if i > 0 {
			b.WriteString(",")
		}
		b.WriteString(strconv.Quote(f.Name) + ":")
		switch f.Kind {
		case "int":
			b.WriteString(strconv.FormatInt(vals[f.Name], 10))
		case "enum":
			b.WriteString(strconv.Quote(f.Enum[0]))
		case "str":
			b.WriteString(`""`)
		}
	}
	b.WriteString("}")
	return b.String()
}

// Accepts runs the mask over text character by character.
func (m Mask) Accepts(text string) bool {
	rs := []rune(text)
	for i := range rs {
		allowed, ok := m.Allowed(string(rs[:i]))
		if !ok || !(allowed[rs[i]] || (allowed['*'] && rs[i] != '"')) {
			return false
		}
	}
	end, ok := m.Allowed(text)
	return ok && len(end) == 0
}

// Validate parses JSON and proves it inhabits the schema refinement
// ("output-verify"): exactly the schema's fields, ints in range, enums
// from the set, strings within length, and the difference constraints.
func (sc *Schema) Validate(text string) error {
	var obj map[string]any
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	if err := dec.Decode(&obj); err != nil {
		return fmt.Errorf("llm: output for %s is not a JSON object: %v", sc.Name, err)
	}
	if len(obj) != len(sc.Fields) {
		return fmt.Errorf("llm: output for %s has %d fields, schema has %d", sc.Name, len(obj), len(sc.Fields))
	}
	ints := map[string]int64{}
	for _, f := range sc.Fields {
		v, ok := obj[f.Name]
		if !ok {
			return fmt.Errorf("llm: output for %s lacks %s", sc.Name, f.Name)
		}
		switch f.Kind {
		case "int":
			num, ok := v.(json.Number)
			x, err := num.Int64()
			if !ok || err != nil || x < f.Lo || x > f.Hi {
				return fmt.Errorf("llm: %s.%s = %v outside [%d, %d]", sc.Name, f.Name, v, f.Lo, f.Hi)
			}
			ints[f.Name] = x
		case "enum":
			s, ok := v.(string)
			found := false
			for _, e := range f.Enum {
				found = found || (ok && s == e)
			}
			if !found {
				return fmt.Errorf("llm: %s.%s = %v not in %v", sc.Name, f.Name, v, f.Enum)
			}
		case "str":
			s, ok := v.(string)
			if !ok || (f.Max >= 0 && len(s) > f.Max) {
				return fmt.Errorf("llm: %s.%s is not a string of at most %d bytes", sc.Name, f.Name, f.Max)
			}
		}
	}
	for _, c := range sc.Constraints {
		a, b := ints[c[0]], ints[c[2]]
		ok := map[string]bool{"<": a < b, "<=": a <= b, "=": a == b}[c[1]]
		if !ok {
			return fmt.Errorf("llm: output for %s violates %s %s %s", sc.Name, c[0], c[1], c[2])
		}
	}
	return nil
}

// Tokens splits text into word, number and punctuation tokens with a
// leading-space convention, the pre-tokenization of GPT-2-style BPE.
func Tokens(text string) []string {
	var out []string
	rs := []rune(text)
	for i := 0; i < len(rs); {
		start := i
		if rs[i] == ' ' && i+1 < len(rs) && rs[i+1] != ' ' {
			i++
		}
		switch {
		case i < len(rs) && unicode.IsLetter(rs[i]):
			for i < len(rs) && unicode.IsLetter(rs[i]) {
				i++
			}
		case i < len(rs) && unicode.IsDigit(rs[i]):
			for i < len(rs) && unicode.IsDigit(rs[i]) {
				i++
			}
		default:
			i++
		}
		out = append(out, string(rs[start:i]))
	}
	return out
}

// Grade counts tokens and cost per prompt/completion ("token-grade").
func (g Program) Grade() (map[string][2]int, int64) {
	out := map[string][2]int{}
	total := 0
	for id, p := range g.Prompts {
		c := g.Completions[id]
		pt, ct := len(Tokens(p)), len(Tokens(c))
		out[id] = [2]int{pt, ct}
		total += pt + ct
	}
	return out, int64(total) * g.Price / 1000
}

// PlanCache plans KV-cache reuse ("kv-cache-plan"): prompts are inserted
// into a token trie in sorted order; each reuses the longest token prefix
// already cached, which is exact-match by construction so the reused keys
// and values are identical to recomputation.
func (g Program) PlanCache() (map[string]int, int) {
	type node struct{ kids map[string]*node }
	root := &node{kids: map[string]*node{}}
	var ids []string
	for id := range g.Prompts {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	reuse := map[string]int{}
	saved := 0
	for _, id := range ids {
		n := root
		shared := 0
		matching := true
		for _, tok := range Tokens(g.Prompts[id]) {
			next, ok := n.kids[tok]
			if !ok {
				next = &node{kids: map[string]*node{}}
				n.kids[tok] = next
				matching = false
			} else if matching {
				shared++
			}
			n = next
		}
		reuse[id] = shared
		saved += shared
	}
	return reuse, saved
}

// Shield enforces runtime assurance on proposed actions ("llm-shield-
// check"): an action is allowed only when its verb is guarded and its
// amount is within the guard's limit; unguarded verbs are blocked.
func (g Program) Shield() map[string]string {
	out := map[string]string{}
	for _, p := range g.Proposals {
		key := p.Verb
		if p.Amount != 0 {
			key = fmt.Sprintf("%s %d", p.Verb, p.Amount)
		}
		bound, ok := g.Shields[p.Verb]
		switch {
		case !ok:
			out[key] = "block: unknown action"
		case p.Amount > bound:
			out[key] = fmt.Sprintf("block: exceeds %d", bound)
		default:
			out[key] = "allow"
		}
	}
	return out
}

// ShieldSource is the HILANG module of the action shield ("llm-shield-
// check"):
//
//	decl_shield (verb : String) (amount : Int) : Bool
//
// true exactly for a guarded verb with an amount within its limit, so the
// runtime executes a model's proposal only when the shield allows it.
func (g Program) ShieldSource() (string, string) {
	name := typed.Base(g.Decl) + "_shield"
	verbs := make([]string, 0, len(g.Shields))
	for v := range g.Shields {
		verbs = append(verbs, v)
	}
	sort.Strings(verbs)
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s where\n", name)
	b.WriteString("  /// Whether the model may perform verb with amount.\n")
	fmt.Fprintf(&b, "  total fn %s (verb : String) (amount : Int) : Bool\n    = ", name)
	for _, v := range verbs {
		fmt.Fprintf(&b, "if string_eq verb %s then amount ≤ %d else ", strconv.Quote(v), g.Shields[v])
	}
	b.WriteString("false\n")
	return b.String(), name
}

// ValidatorSource is the HILANG module of a schema's refinement
// ("output-verify"):
//
//	Schema_valid (f₁ : T₁) … (fₙ : Tₙ) : Bool
//
// with one parameter per field in declaration order (Int for integers,
// String otherwise), true exactly for the objects the schema admits:
// integers within their bounds, a choice among the choices, text within
// its length, and every constraint. The parameters are named v1 … vn.
func (sc *Schema) ValidatorSource() (string, string, error) {
	if !ident(sc.Name) {
		return "", "", domains.Diagnostic(DiagCode, sc.Span, "schema name %q cannot name its validator", sc.Name)
	}
	name := sc.Name + "_valid"
	param := map[string]string{}
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s where\n", name)
	fmt.Fprintf(&b, "  /// Whether an object inhabits schema %s (fields in order:", sc.Name)
	for i, f := range sc.Fields {
		fmt.Fprintf(&b, " %s", f.Name)
		param[f.Name] = fmt.Sprintf("v%d", i+1)
	}
	b.WriteString(").\n")
	fmt.Fprintf(&b, "  total fn %s", name)
	var conds []string
	for i, f := range sc.Fields {
		v := fmt.Sprintf("v%d", i+1)
		switch f.Kind {
		case "int":
			fmt.Fprintf(&b, " (%s : Int)", v)
			conds = append(conds, fmt.Sprintf("%d ≤ %s && %s ≤ %d", f.Lo, v, v, f.Hi))
		case "enum":
			fmt.Fprintf(&b, " (%s : String)", v)
			var alts []string
			for _, e := range f.Enum {
				alts = append(alts, fmt.Sprintf("string_eq %s %s", v, strconv.Quote(e)))
			}
			conds = append(conds, "("+strings.Join(alts, " || ")+")")
		case "str":
			fmt.Fprintf(&b, " (%s : String)", v)
			if f.Max >= 0 {
				conds = append(conds, fmt.Sprintf("string_len %s ≤ %d", v, f.Max))
			}
		}
	}
	for _, c := range sc.Constraints {
		op := map[string]string{"<": "<", "<=": "≤", "=": "="}[c[1]]
		conds = append(conds, fmt.Sprintf("%s %s %s", param[c[0]], op, param[c[2]]))
	}
	if len(conds) == 0 {
		conds = []string{"true"}
	}
	fmt.Fprintf(&b, " : Bool\n    = %s\n", strings.Join(conds, " && "))
	return b.String(), name, nil
}

// Values decodes an output object into the validator's arguments, in
// field order: integers, and strings for choices and text.
func (sc *Schema) Values(text string) ([]any, error) {
	if err := sc.Validate(text); err != nil {
		return nil, err
	}
	var obj map[string]any
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	if err := dec.Decode(&obj); err != nil {
		return nil, err
	}
	out := make([]any, len(sc.Fields))
	for i, f := range sc.Fields {
		if f.Kind == "int" {
			n, err := obj[f.Name].(json.Number).Int64()
			if err != nil {
				return nil, err
			}
			out[i] = n
		} else {
			out[i] = obj[f.Name].(string)
		}
	}
	return out, nil
}

// GBNF is the schema's constrained-decoding grammar in the GBNF notation
// of llama.cpp ("constrained-decode-lower"): the JSON objects with the
// schema's fields in declaration order and no whitespace, integers as
// optionally signed digit strings, choices as their quoted strings, and
// text as quoted printable ASCII without quotes or backslashes (one byte
// per character), bounded by repetition when the schema bounds its
// length.
func (sc *Schema) GBNF() string {
	var b strings.Builder
	rule := func(s string) string { return strings.ToLower(sc.Name) + "-" + s }
	var parts []string
	parts = append(parts, `"{"`)
	for i, f := range sc.Fields {
		if i > 0 {
			parts = append(parts, `","`)
		}
		parts = append(parts, strconv.Quote(strconv.Quote(f.Name)+":"), rule(fmt.Sprint(i+1)))
	}
	parts = append(parts, `"}"`)
	fmt.Fprintf(&b, "%s ::= %s\n", rule("root"), strings.Join(parts, " "))
	for i, f := range sc.Fields {
		fmt.Fprintf(&b, "%s ::= ", rule(fmt.Sprint(i+1)))
		switch f.Kind {
		case "int":
			b.WriteString(`"-"? [0-9]+`)
		case "enum":
			var alts []string
			for _, e := range f.Enum {
				alts = append(alts, strconv.Quote(strconv.Quote(e)))
			}
			b.WriteString(strings.Join(alts, " | "))
		case "str":
			if f.Max >= 0 {
				fmt.Fprintf(&b, `"\"" [ !#-[\]-~]{0,%d} "\""`, f.Max)
			} else {
				b.WriteString(`"\"" [ !#-[\]-~]* "\""`)
			}
		}
		b.WriteString("\n")
	}
	return b.String()
}

func ident(name string) bool {
	if name == "" || name[0] >= '0' && name[0] <= '9' {
		return false
	}
	for _, r := range name {
		if !(r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9') {
			return false
		}
	}
	return true
}

// Render typechecks a fill against its template ("prompt-template-
// typecheck"): every hole filled exactly once with a value of its type and
// no argument for a hole the template lacks; text values are escaped so
// they cannot open holes or forge role markers (newline-prefixed
// "System:"/"User:"/"Assistant:" lines).
func (g Program) Render(f Fill) (string, error) {
	tpl, ok := g.Templates[f.Template]
	if !ok {
		return "", domains.Diagnostic(DiagCode, f.Span, "%s: unknown template %s", g.Decl, f.Template)
	}
	args := map[string]Arg{}
	for _, a := range f.Args {
		if _, dup := args[a.Name]; dup {
			return "", domains.Diagnostic(DiagCode, f.Span, "%s: hole %s is bound twice", g.Decl, a.Name)
		}
		args[a.Name] = a
	}
	escape := strings.NewReplacer("{{", "{\u200b{", "}}", "}\u200b}", "\nSystem:", "\n\\System:", "\nUser:", "\n\\User:", "\nAssistant:", "\n\\Assistant:")
	var b strings.Builder
	for _, p := range tpl {
		if p.Kind == "say" {
			b.WriteString(p.Text)
			continue
		}
		a, ok := args[p.Text]
		if !ok {
			return "", domains.Diagnostic(DiagCode, f.Span, "%s: hole %s of %s is unfilled", g.Decl, p.Text, f.Template)
		}
		if a.Kind != p.Kind {
			return "", domains.Diagnostic(DiagCode, f.Span, "%s: hole %s of %s takes %s, the fill gives %s", g.Decl, p.Text, f.Template, kindName(p.Kind), kindName(a.Kind))
		}
		if a.Kind == "int" {
			b.WriteString(strconv.FormatInt(a.Int, 10))
		} else {
			b.WriteString(escape.Replace(a.Text))
		}
		delete(args, p.Text)
	}
	for n := range args {
		return "", domains.Diagnostic(DiagCode, f.Span, "%s: %s has no hole %s", g.Decl, f.Template, n)
	}
	return b.String(), nil
}

func kindName(k string) string {
	if k == "int" {
		return "an Int"
	}
	return "text"
}
