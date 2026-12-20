package core

import (
	"fmt"
	"slices"
	"strings"
	"unicode"

	"hilang/internal/syntax"
)

// The attribute registry is the one list of the attributes HILANG knows:
// for each, the declarations it may annotate, the arguments it takes and
// whether it exposes the function it marks to a caller outside the
// program's own calls. The elaborator rejects any other attribute, an
// attribute where it does not apply and malformed arguments; every pass,
// domain and backend reads attributes through the accessors below, which
// accept only registered names.
//
// CORE records an attribute as text, `name` or `name(v1,v2)`; a value is
// a name, a natural number or a string without commas, parentheses or
// control characters, so the text splits back into exactly its values.

// AttrKind is the kind of value an attribute parameter takes.
type AttrKind uint8

const (
	// AttrKindNat is a natural number written in decimal.
	AttrKindNat AttrKind = iota
	// AttrKindName is a name: an identifier, possibly qualified (`std::int`).
	AttrKindName
	// AttrKindText is any value: a name, number or string.
	AttrKindText
	// AttrKindEnum is one of the parameter's Enum words.
	AttrKindEnum
)

// AttrParam is one parameter of an attribute.
type AttrParam struct {
	Name string
	Kind AttrKind
	Enum []string
}

// AttrSites is the set of places an attribute may be written: declaration
// kinds, and the module header.
type AttrSites uint32

const siteModule AttrSites = 1 << 31

func attrSites(kinds ...syntax.DeclKind) AttrSites {
	var s AttrSites
	for _, k := range kinds {
		s |= 1 << k
	}
	return s
}

// AttrSpec is a registered attribute.
type AttrSpec struct {
	Name  string
	Sites AttrSites
	// Params are the attribute's parameters in order; the first Min are
	// required. With Variadic the last parameter repeats (at least once
	// when it is required).
	Params   []AttrParam
	Min      int
	Variadic bool
	// Repeat permits the attribute more than once on one declaration.
	Repeat bool
	// Exposes marks a function that a caller outside the program's own
	// calls runs: a C caller, the interrupt vector, a kernel loader, a
	// VM image's host or a test harness. Such a caller passes values the
	// program may still hold, so no parameter of the function is unique,
	// and its parameter list is an ABI no layout pass may change.
	Exposes bool
	// Derived attributes are written by the elaborator, never in source.
	Derived bool
}

var (
	attrOnFn      = attrSites(syntax.DeclFn)
	attrOnTheorem = attrSites(syntax.DeclTheorem, syntax.DeclLemma)
	attrOnEffect  = attrSites(syntax.DeclEffect)
	attrOnData    = attrSites(syntax.DeclData, syntax.DeclStructure)
	attrOnStruct  = attrSites(syntax.DeclStructure)
	attrOnImport  = attrSites(syntax.DeclImport)
	attrRegistry  = map[string]*AttrSpec{}
)

func attrNat(name string) AttrParam   { return AttrParam{Name: name, Kind: AttrKindNat} }
func attrNameP(name string) AttrParam { return AttrParam{Name: name, Kind: AttrKindName} }
func attrTextP(name string) AttrParam { return AttrParam{Name: name, Kind: AttrKindText} }
func attrEnumP(name string, words ...string) AttrParam {
	return AttrParam{Name: name, Kind: AttrKindEnum, Enum: words}
}

func registerAttrs(specs ...AttrSpec) {
	for i := range specs {
		s := &specs[i]
		if _, dup := attrRegistry[s.Name]; dup {
			panic("core: attribute " + s.Name + " is registered twice")
		}
		attrRegistry[s.Name] = s
	}
}

func init() {
	registerAttrs(
		// Modules, imports and the language.
		AttrSpec{Name: noPrelude, Sites: siteModule},
		AttrSpec{Name: openAttr, Sites: attrOnImport},
		AttrSpec{Name: "law", Sites: attrOnTheorem},
		AttrSpec{Name: "native", Sites: attrOnEffect},
		AttrSpec{Name: "state", Sites: attrOnEffect},
		AttrSpec{Name: "repr", Sites: attrOnData, Params: []AttrParam{attrEnumP("representation", "sentinel", "packed", "unboxed"), attrNat("value")}, Min: 1},
		AttrSpec{Name: "size", Sites: attrOnFn, Params: []AttrParam{attrNat("bytes")}, Min: 1},
		// The platform: C, interrupts and eBPF.
		AttrSpec{Name: "extern", Sites: attrOnFn, Params: []AttrParam{attrEnumP("language", "c"), attrTextP("symbol")}, Min: 1, Exposes: true},
		AttrSpec{Name: "variadic", Sites: attrOnFn, Params: []AttrParam{attrNat("fixed")}, Min: 1},
		AttrSpec{Name: "export", Sites: attrOnFn, Params: []AttrParam{attrEnumP("language", "c"), attrTextP("symbol")}, Exposes: true},
		AttrSpec{Name: interruptAttr, Params: []AttrParam{attrNat("vector")}, Min: 1, Exposes: true, Derived: true},
		AttrSpec{Name: "section", Sites: attrOnFn, Params: []AttrParam{attrTextP("section")}, Min: 1, Exposes: true},
		AttrSpec{Name: "license", Sites: attrOnFn, Params: []AttrParam{attrTextP("license")}, Min: 1},
		AttrSpec{Name: "bpf_map", Sites: attrOnFn, Params: []AttrParam{attrNameP("kind"), attrNat("maxEntries")}, Min: 2},
		AttrSpec{Name: "ebpf", Sites: attrOnFn, Exposes: true},
		AttrSpec{Name: "wasm", Sites: attrOnFn, Exposes: true},
		AttrSpec{Name: "pcc", Sites: attrOnFn, Exposes: true},
		// Testing and semantics.
		AttrSpec{Name: "property", Sites: attrOnFn, Exposes: true},
		AttrSpec{Name: "litmus", Sites: attrOnFn, Exposes: true},
		AttrSpec{Name: "forbid", Sites: attrOnFn, Params: []AttrParam{attrNat("outcome")}, Min: 1, Variadic: true},
		AttrSpec{Name: "fuzz", Sites: attrOnFn},
		AttrSpec{Name: "oracle", Sites: attrOnFn},
		AttrSpec{Name: "metamorphic", Sites: attrOnFn, Params: []AttrParam{attrNameP("relation")}, Min: 1, Variadic: true},
		AttrSpec{Name: "corecursive", Sites: attrOnFn},
		AttrSpec{Name: "rewrite", Sites: attrOnFn},
		// Proof engineering.
		AttrSpec{Name: "propose", Sites: attrOnTheorem, Params: []AttrParam{attrTextP("script")}, Min: 1, Repeat: true},
		AttrSpec{Name: "failed", Sites: attrOnTheorem, Params: []AttrParam{attrTextP("script")}, Min: 1, Repeat: true},
		AttrSpec{Name: "learned", Sites: attrOnTheorem, Params: []AttrParam{attrNat("observations")}},
		AttrSpec{Name: "verina", Sites: attrOnFn},
		// Security.
		AttrSpec{Name: "crypto", Sites: attrOnFn, Params: []AttrParam{attrNameP("spec")}},
		AttrSpec{Name: "secret", Sites: attrOnFn, Params: []AttrParam{attrNameP("parameter")}, Min: 1, Variadic: true, Repeat: true},
		AttrSpec{Name: "spec_ct", Sites: attrOnFn},
		AttrSpec{Name: "cfi", Sites: attrOnFn},
		AttrSpec{Name: "sfi", Sites: attrOnFn},
		AttrSpec{Name: "material", Sites: attrOnFn, Params: []AttrParam{attrNameP("module"), attrTextP("digest")}, Min: 2, Repeat: true},
		AttrSpec{Name: "provenance", Sites: attrOnFn},
		AttrSpec{Name: "component", Sites: attrOnFn},
		AttrSpec{Name: "equivalent", Sites: attrOnFn, Params: []AttrParam{attrNameP("component")}, Min: 1, Repeat: true},
		AttrSpec{Name: "domain", Sites: attrOnFn, Params: []AttrParam{attrNameP("domain")}, Min: 1},
		AttrSpec{Name: "platform", Sites: attrOnFn, Params: []AttrParam{attrNameP("effect")}, Min: 1},
		AttrSpec{Name: "actor", Sites: attrOnEffect},
		AttrSpec{Name: "opaque", Sites: attrOnData, Params: []AttrParam{attrNameP("operation")}, Min: 1, Variadic: true},
		AttrSpec{Name: "comptime", Sites: attrOnFn},
		AttrSpec{Name: "deterministic", Sites: attrOnFn},
		// Agents.
		AttrSpec{Name: "grants", Sites: attrOnFn, Params: []AttrParam{attrNameP("capability")}, Min: 1, Variadic: true, Repeat: true},
		AttrSpec{Name: "skill", Sites: attrOnFn},
		// Probabilistic models and fairness.
		AttrSpec{Name: "independent", Sites: attrOnFn, Params: []AttrParam{attrNameP("x"), attrNameP("y")}, Min: 2, Repeat: true},
		AttrSpec{Name: "posterior", Sites: attrOnFn, Params: []AttrParam{attrNat("v"), attrNat("lo"), attrNat("hi")}, Min: 3, Repeat: true},
		AttrSpec{Name: "counterfactual", Sites: attrOnFn, Params: []AttrParam{attrNat("x"), attrNat("y"), attrNat("lo"), attrNat("hi")}, Min: 4, Repeat: true},
		AttrSpec{Name: "parity", Sites: attrOnFn, Params: []AttrParam{attrNat("ε")}, Min: 1},
		AttrSpec{Name: "opportunity", Sites: attrOnFn, Params: []AttrParam{attrNat("ε")}, Min: 1},
		AttrSpec{Name: "admissible", Sites: attrOnFn, Params: []AttrParam{attrNameP("feature")}, Min: 1, Variadic: true, Repeat: true},
		// Types.
		AttrSpec{Name: "subtype", Sites: attrOnStruct, Params: []AttrParam{attrNameP("supertype")}, Min: 1},
		AttrSpec{Name: "quotient", Sites: attrOnFn, Params: []AttrParam{attrNameP("relation")}, Min: 1},
		AttrSpec{Name: "reversible", Sites: attrOnFn, Params: []AttrParam{attrNameP("inverse")}, Min: 1},
		AttrSpec{Name: "key", Sites: attrOnStruct, Params: []AttrParam{attrNameP("field")}, Min: 1, Variadic: true, Repeat: true},
		// Data layout and locality.
		AttrSpec{Name: "layout", Sites: attrOnData, Params: []AttrParam{attrEnumP("layout", "soa", "tagged")}, Min: 1},
		AttrSpec{Name: "hot_fields", Sites: attrOnStruct, Params: []AttrParam{attrNameP("field")}, Min: 1, Variadic: true},
		AttrSpec{Name: "prefetch", Sites: attrOnFn, Params: []AttrParam{attrNat("distance")}},
		AttrSpec{Name: "numa", Sites: attrOnFn, Params: []AttrParam{attrNat("node")}, Min: 1},
		AttrSpec{Name: "footprint", Sites: attrOnFn, Params: []AttrParam{attrNat("bytes")}, Min: 1},
		AttrSpec{Name: "poll", Sites: attrOnFn},
		AttrSpec{Name: "poly", Sites: attrOnFn, Params: []AttrParam{attrEnumP("schedule", "identity", "interchange", "skew", "tile"), attrNat("size")}},
		// Program transformations.
		AttrSpec{Name: "grad", Sites: attrOnFn},
		AttrSpec{Name: "incr", Sites: attrOnFn},
		AttrSpec{Name: "diverse", Sites: attrOnFn, Params: []AttrParam{attrNat("variants")}, Min: 1},
		AttrSpec{Name: "upgrade", Sites: attrOnFn, Params: []AttrParam{attrNameP("old")}, Min: 1},
		AttrSpec{Name: "schedule", Sites: attrOnFn},
		AttrSpec{Name: "verify_link", Sites: attrOnFn},
		// Hardware, accelerators and cryptographic computation.
		AttrSpec{Name: "hls", Sites: attrOnFn, Params: []AttrParam{attrNat("latency"), attrNat("area"), attrNameP("units")}},
		AttrSpec{Name: "hw", Sites: attrOnFn},
		AttrSpec{Name: "fsm", Sites: attrOnFn},
		AttrSpec{Name: "cgra", Sites: attrOnFn, Params: []AttrParam{attrNameP("target")}},
		AttrSpec{Name: "shader", Sites: attrOnFn},
		AttrSpec{Name: "differentiable", Sites: attrOnFn},
		AttrSpec{Name: "zk", Sites: attrOnFn},
		AttrSpec{Name: "ivc", Sites: attrOnFn, Params: []AttrParam{attrNat("steps"), attrNat("state")}, Min: 2, Variadic: true},
		AttrSpec{Name: "fhe", Sites: attrOnFn, Params: []AttrParam{attrNat("η"), attrNat("ρ")}},
		AttrSpec{Name: "mpc", Sites: attrOnFn, Params: []AttrParam{attrNat("parties")}, Min: 1},
		// Separation logic and persistence.
		AttrSpec{Name: "sl", Sites: attrOnFn, Params: []AttrParam{attrNameP("spec")}, Min: 1},
		AttrSpec{Name: "pmem", Sites: attrOnFn, Params: []AttrParam{attrNameP("recovery")}, Min: 1},
		// Scheduling and energy.
		AttrSpec{Name: "slo", Sites: attrOnFn, Params: []AttrParam{attrNat("µs")}, Min: 1},
		AttrSpec{Name: "phase", Sites: attrOnFn, Params: []AttrParam{attrNat("kcycles")}, Min: 1},
	)
}

// Attributes lists the registered attributes by name.
func Attributes() []*AttrSpec {
	out := make([]*AttrSpec, 0, len(attrRegistry))
	for _, s := range attrRegistry {
		out = append(out, s)
	}
	slices.SortFunc(out, func(a, b *AttrSpec) int { return strings.Compare(a.Name, b.Name) })
	return out
}

// LookupAttr returns the registered attribute name.
func LookupAttr(name string) (*AttrSpec, bool) {
	s, ok := attrRegistry[name]
	return s, ok
}

// attrSpec returns the registered attribute name; a consumer asking for
// any other is a compiler bug.
func attrSpec(name string) *AttrSpec {
	s, ok := attrRegistry[name]
	if !ok {
		panic("core: attribute " + name + " is not registered")
	}
	return s
}

// Signature spells the attribute with its parameters: `hls(latency, area, units)`.
func (s *AttrSpec) Signature() string {
	if len(s.Params) == 0 {
		return s.Name
	}
	names := make([]string, len(s.Params))
	for i, p := range s.Params {
		names[i] = p.Name
		if p.Kind == AttrKindEnum {
			names[i] = strings.Join(p.Enum, "|")
		}
		if i >= s.Min {
			names[i] = "[" + names[i] + "]"
		}
	}
	if s.Variadic {
		names[len(names)-1] += ", …"
	}
	return s.Name + "(" + strings.Join(names, ", ") + ")"
}

// FormatAttr is the CORE text of attribute name with values args.
func FormatAttr(name string, args ...string) string {
	attrSpec(name)
	if len(args) == 0 {
		return name
	}
	return name + "(" + strings.Join(args, ",") + ")"
}

// AttrName is the name of an attribute's CORE text (`repr(packed,16)` → repr).
func AttrName(text string) string {
	if i := strings.IndexByte(text, '('); i >= 0 {
		return text[:i]
	}
	return text
}

// AttrArgs is the values of an attribute's CORE text (`repr(packed,16)` →
// [packed 16]); none without parentheses.
func AttrArgs(text string) []string {
	i := strings.IndexByte(text, '(')
	if i < 0 {
		return nil
	}
	return strings.Split(text[i+1:len(text)-1], ",")
}

// Attr returns the values of d's attribute name; ok is false when d does
// not carry it.
func (d *Decl) Attr(name string) (args []string, ok bool) {
	attrSpec(name)
	for _, a := range d.Attributes {
		if AttrName(a) == name {
			return AttrArgs(a), true
		}
	}
	return nil, false
}

// HasAttr reports whether d carries attribute name.
func (d *Decl) HasAttr(name string) bool {
	_, ok := d.Attr(name)
	return ok
}

// AttrEach returns the values of every occurrence of d's attribute name,
// in source order.
func (d *Decl) AttrEach(name string) [][]string {
	attrSpec(name)
	var out [][]string
	for _, a := range d.Attributes {
		if AttrName(a) == name {
			out = append(out, AttrArgs(a))
		}
	}
	return out
}

// Exposed reports whether an attribute of d exposes it to a caller outside
// the program's own calls (AttrSpec.Exposes).
func (d *Decl) Exposed() bool {
	return slices.ContainsFunc(d.Attributes, func(a string) bool { return attrSpec(AttrName(a)).Exposes })
}

// HasSyntaxAttr reports whether the source attributes attrs include name.
func HasSyntaxAttr(attrs []syntax.Attribute, name string) bool {
	attrSpec(name)
	for _, a := range attrs {
		for _, arg := range a.Args {
			if arg.Name == name {
				return true
			}
		}
	}
	return false
}

// checkAttributes rejects an unknown attribute, an attribute where it does
// not apply, one written twice that may appear once, and malformed
// arguments, anywhere in f.
func checkAttributes(f *syntax.File) error {
	if err := checkAttrList(f.Attributes, siteModule, "the module header"); err != nil {
		return err
	}
	return checkDeclAttrs(f.Decls)
}

func checkDeclAttrs(ds []syntax.Decl) error {
	for i := range ds {
		d := &ds[i]
		kind := d.Kind.String()
		where := "a " + kind + " declaration"
		if strings.ContainsRune("aeiou", rune(kind[0])) {
			where = "an " + kind + " declaration"
		}
		if err := checkAttrList(d.Attributes, attrSites(d.Kind), where); err != nil {
			return err
		}
		if err := checkDeclAttrs(d.Where); err != nil {
			return err
		}
	}
	return nil
}

func checkAttrList(attrs []syntax.Attribute, site AttrSites, where string) error {
	seen := map[string]bool{}
	for _, a := range attrs {
		if len(a.Args) == 0 {
			return typeError(a.Span, "the attribute @[] names no attribute")
		}
		for i := range a.Args {
			arg := &a.Args[i]
			s, ok := attrRegistry[arg.Name]
			switch {
			case !ok:
				return typeError(arg.Span, "unknown attribute @[%s]", arg.Name)
			case s.Derived:
				return typeError(arg.Span, "@[%s] is not written: the compiler derives it", s.Name)
			case s.Sites&site == 0:
				return typeError(arg.Span, "@[%s] does not apply to %s; it applies to %s", s.Name, where, s.Sites)
			case seen[s.Name] && !s.Repeat:
				return typeError(arg.Span, "@[%s] is written twice", s.Name)
			}
			seen[s.Name] = true
			if err := s.checkArgs(arg); err != nil {
				return err
			}
		}
	}
	return nil
}

// String lists the places of s: `fn, data or structure declarations`.
func (s AttrSites) String() string {
	if s == siteModule {
		return "the module header"
	}
	var kinds []string
	for k := syntax.DeclImport; k <= syntax.DeclMutual; k++ {
		if s&attrSites(k) != 0 {
			kinds = append(kinds, k.String())
		}
	}
	if len(kinds) > 1 {
		return strings.Join(kinds[:len(kinds)-1], ", ") + " or " + kinds[len(kinds)-1] + " declarations"
	}
	return kinds[0] + " declarations"
}

func (s *AttrSpec) checkArgs(arg *syntax.AttrArg) error {
	n := len(arg.Values)
	if n < s.Min || n > len(s.Params) && !s.Variadic {
		if len(s.Params) == 0 {
			return typeError(arg.Span, "@[%s] takes no arguments", s.Name)
		}
		var count string
		switch {
		case s.Variadic:
			count = fmt.Sprintf("at least %d", s.Min)
		case s.Min == len(s.Params):
			count = fmt.Sprint(s.Min)
		case s.Min == 0:
			count = fmt.Sprintf("at most %d", len(s.Params))
		default:
			count = fmt.Sprintf("%d to %d", s.Min, len(s.Params))
		}
		return typeError(arg.Span, "@[%s] takes %s arguments, not %d: @[%s]", s.Name, count, n, s.Signature())
	}
	for i, v := range arg.Values {
		p := s.Params[min(i, len(s.Params)-1)]
		if err := p.check(v); err != nil {
			return typeError(arg.ValueSpans[i], "@[%s]: %s %v", s.Signature(), p.Name, err)
		}
	}
	return nil
}

func (p AttrParam) check(v string) error {
	switch p.Kind {
	case AttrKindNat:
		if v == "" || strings.Trim(v, "0123456789") != "" {
			return fmt.Errorf("is a natural number, not %q", v)
		}
	case AttrKindName:
		if !isAttrName(v) {
			return fmt.Errorf("is a name, not %q", v)
		}
	case AttrKindText:
		if v == "" || strings.ContainsAny(v, ",()") || strings.ContainsFunc(v, unicode.IsControl) {
			return fmt.Errorf("is a non-empty value without commas, parentheses or control characters, not %q", v)
		}
	case AttrKindEnum:
		if !slices.Contains(p.Enum, v) {
			return fmt.Errorf("is one of %s, not %q", strings.Join(p.Enum, ", "), v)
		}
	}
	return nil
}

// isAttrName reports an identifier, possibly qualified.
func isAttrName(v string) bool {
	for part := range strings.SplitSeq(v, "::") {
		if part == "" {
			return false
		}
		for i, r := range part {
			if !unicode.IsLetter(r) && r != '_' && (i == 0 || !unicode.IsDigit(r) && r != '\'') {
				return false
			}
		}
	}
	return true
}
