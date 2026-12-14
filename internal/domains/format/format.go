// Package format implements the binary-format passes of §22.6 over the
// program's std::grammar formats (constant `Format` values) and examples:
// well-formedness of a layout, a parser and printer generated for each
// format as HILANG code with its kernel-proved round trip parse ∘ print = id,
// the inverse laws checked on the examples through the library's
// interpreter, and the bytes each parser shares with its input instead of
// copying.
package format

import (
	"fmt"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected format or example.
const DiagCode = "domain-format"

const lib = "std::grammar::"

// Field is one field of a layout.
type Field struct {
	Kind  string // Magic, U8, U16 or Rest
	Name  string
	Magic int64
}

// Format is a constant format of the program.
type Format struct {
	Decl   string
	Span   ir.Span
	Name   string
	Fields []Field
}

// Example is a byte sequence a format must accept.
type Example struct {
	Decl   string
	Span   ir.Span
	Format string // the format's declaration
	Bytes  []int64
}

// Extract returns the program's constant formats and examples.
func Extract(v *domains.View) ([]Format, []Example, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var fs []Format
	for _, g := range typed.Globals(v, lib+"Format") {
		if !g.Constant {
			continue
		}
		f, err := read(r, g.Value, g.Decl)
		if err != nil {
			return nil, nil, err
		}
		fs = append(fs, f)
	}
	var es []Example
	for _, g := range typed.Globals(v, lib+"Example") {
		if !g.Constant {
			continue
		}
		layout, err := r.Field(g.Value, "layout", g.Decl.Span)
		if err != nil {
			return nil, nil, err
		}
		bytes, err := r.Field(g.Value, "bytes", g.Decl.Span)
		if err != nil {
			return nil, nil, err
		}
		bs, err := r.Ints(bytes, g.Decl.Span, "an example's bytes")
		if err != nil {
			return nil, nil, err
		}
		es = append(es, Example{Decl: g.Decl.Name, Span: g.Decl.Span, Format: layout.Via, Bytes: bs})
	}
	return fs, es, nil
}

func read(r typed.Reader, v domains.Value, d *core.Decl) (Format, error) {
	f := Format{Decl: d.Name, Span: d.Span}
	var err error
	if f.Name, err = r.StrField(v, "formatName", d.Span); err != nil {
		return f, err
	}
	fv, err := r.Field(v, "fields", d.Span)
	if err != nil {
		return f, err
	}
	items, err := r.List(fv, d.Span, "a format's fields")
	if err != nil {
		return f, err
	}
	for _, it := range items {
		x := Field{Kind: typed.Ctor(it)}
		if len(it.Fields) != 1 {
			return f, domains.Diagnostic(DiagCode, d.Span, "%s: %s is not a field", d.Name, it)
		}
		switch x.Kind {
		case "Magic":
			x.Magic, err = r.Int(it.Fields[0], d.Span, "a magic byte")
		case "U8", "U16", "Rest":
			x.Name, err = r.Str(it.Fields[0], d.Span, "a field name")
		default:
			return f, domains.Diagnostic(DiagCode, d.Span, "%s: %s is not a field", d.Name, it)
		}
		if err != nil {
			return f, err
		}
		f.Fields = append(f.Fields, x)
	}
	return f, nil
}

// Check validates a layout: magic numbers are bytes, field names are
// distinct identifiers, and only the last field takes the rest of the
// input.
func (f Format) Check() error {
	seen := map[string]bool{}
	for i, x := range f.Fields {
		switch x.Kind {
		case "Magic":
			if x.Magic < 0 || x.Magic > 255 {
				return domains.Diagnostic(DiagCode, f.Span, "%s: the magic number %d is not a byte", f.Decl, x.Magic)
			}
			continue
		case "Rest":
			if i != len(f.Fields)-1 {
				return domains.Diagnostic(DiagCode, f.Span, "%s: %s takes the rest of the input but %d fields follow it", f.Decl, x.Name, len(f.Fields)-1-i)
			}
		}
		if !identifier(x.Name) {
			return domains.Diagnostic(DiagCode, f.Span, "%s: the field name %q is not an identifier", f.Decl, x.Name)
		}
		if seen[x.Name] {
			return domains.Diagnostic(DiagCode, f.Span, "%s: two fields are named %s", f.Decl, x.Name)
		}
		seen[x.Name] = true
	}
	return nil
}

func identifier(s string) bool {
	if s == "" {
		return false
	}
	for i, r := range s {
		if !(r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || i > 0 && r >= '0' && r <= '9') {
			return false
		}
	}
	return true
}

// Rest reports whether the format ends with the rest of the input.
func (f Format) Rest() bool {
	return len(f.Fields) > 0 && f.Fields[len(f.Fields)-1].Kind == "Rest"
}

// Source is the parser, printer and round-trip theorem generated for the
// format, as a HILANG module ("parser-gen"): `<decl>_parse` reads the fields
// straight from the input list (no interpretation of the layout),
// `<decl>_print` writes them, and `<decl>_roundtrip` proves that parsing
// what was printed gives the fields back (with the unread input, when the
// format does not take it).
func (f Format) Source() string {
	var params, printed, values []string
	var b strings.Builder
	n := 0
	fresh := func(base string) string { n++; return fmt.Sprintf("%s_%d", base, n) }
	var parse func(i int, in string) string
	parse = func(i int, in string) string {
		if i == len(f.Fields) {
			return fmt.Sprintf("Done %s %s", list(values), in)
		}
		x := f.Fields[i]
		switch x.Kind {
		case "Magic":
			b, rest := fresh("b"), fresh("r")
			return fmt.Sprintf("(match %s with\n        | Nil => Fail\n        | Cons %s %s => if %s = %d then %s else Fail)", in, b, rest, b, x.Magic, parse(i+1, rest))
		case "U8":
			v, rest := "f_"+x.Name, fresh("r")
			values = append(values, "(VByte "+v+")")
			return fmt.Sprintf("(match %s with\n        | Nil => Fail\n        | Cons %s %s => %s)", in, v, rest, parse(i+1, rest))
		case "U16":
			hi, lo, r1, r2 := "f_"+x.Name+"_hi", "f_"+x.Name+"_lo", fresh("r"), fresh("r")
			values = append(values, "(VWord "+hi+" "+lo+")")
			return fmt.Sprintf("(match %s with\n        | Nil => Fail\n        | Cons %s %s => (match %s with\n          | Nil => Fail\n          | Cons %s %s => %s))",
				in, hi, r1, r1, lo, r2, parse(i+1, r2))
		}
		values = append(values, "(VBytes "+in+")")
		return fmt.Sprintf("Done %s Nil", list(values))
	}
	body := parse(0, "bs")
	tail := "rest"
	for _, x := range f.Fields {
		switch x.Kind {
		case "Magic":
			printed = append(printed, fmt.Sprint(x.Magic))
		case "U8":
			params = append(params, "f_"+x.Name)
			printed = append(printed, "f_"+x.Name)
		case "U16":
			params = append(params, "f_"+x.Name+"_hi", "f_"+x.Name+"_lo")
			printed = append(printed, "f_"+x.Name+"_hi", "f_"+x.Name+"_lo")
		case "Rest":
			tail = "f_" + x.Name
		}
	}
	params = append(params, tail)
	var binders []string
	for _, p := range params {
		ty := "Int"
		if p == tail {
			ty = "List Int"
		}
		binders = append(binders, fmt.Sprintf("(%s : %s)", p, ty))
	}
	printBody := tail
	for i := len(printed) - 1; i >= 0; i-- {
		printBody = fmt.Sprintf("Cons %s (%s)", printed[i], printBody)
	}
	var proved []string
	for _, x := range f.Fields {
		switch x.Kind {
		case "U8":
			proved = append(proved, "(VByte f_"+x.Name+")")
		case "U16":
			proved = append(proved, "(VWord f_"+x.Name+"_hi f_"+x.Name+"_lo)")
		case "Rest":
			proved = append(proved, "(VBytes f_"+x.Name+")")
		}
	}
	result := "Done " + list(proved) + " "
	if f.Rest() {
		result += "Nil"
	} else {
		result += "rest"
	}
	name := f.Decl
	fmt.Fprintf(&b, "module generated::%s_format where\n  @[open] import std::grammar\n  @[open] import std::list\n\n", name)
	fmt.Fprintf(&b, "  /// The parser of %s, generated from its layout.\n  total fn %s_parse (bs : List Int) : Parsed (List FValue)\n    = %s\n\n", f.Name, name, body)
	fmt.Fprintf(&b, "  /// The printer of %s.\n  total fn %s_print %s : List Int\n    = %s\n\n", f.Name, name, strings.Join(binders, " "), printBody)
	fmt.Fprintf(&b, "  theorem %s_roundtrip %s : %s_parse (%s_print %s) = %s := by { simp }\n", name, strings.Join(binders, " "), name, name, strings.Join(params, " "), result)
	return b.String()
}

// list renders a list of terms.
func list(xs []string) string {
	out := "Nil"
	for i := len(xs) - 1; i >= 0; i-- {
		out = fmt.Sprintf("(Cons %s %s)", xs[i], out)
	}
	return out
}

// Generate adds every format's generated parser, printer and round-trip
// theorem to the module and replaces each interpretation `parseFormat F bs`
// of a constant format F by F's generated parser ("parser-gen"). It
// returns the rewritten module and the generated functions per format.
func Generate(v *domains.View, fs []Format) (core.ModuleData, map[string][]string, error) {
	out := *v.Data
	out.Decls = append([]core.Decl(nil), v.Data.Decls...)
	added := map[string][]string{}
	for _, f := range fs {
		if err := f.Check(); err != nil {
			return out, nil, err
		}
		gen, err := splice.Elaborate(f.Source())
		if err != nil {
			return out, nil, domains.Diagnostic(DiagCode, f.Span, "%s: %v", f.Decl, err)
		}
		names, err := splice.Add(&out, gen, f.Span)
		if err != nil {
			return out, nil, err
		}
		added[f.Decl] = names
	}
	parsers := map[string]*core.Decl{}
	for _, f := range fs {
		parsers[f.Decl] = typed.Decl(&out, f.Decl+"_parse")
	}
	md, _ := typed.Rewrite(&out, func(t *core.Term) *core.Term {
		name, args := typed.Applied(t)
		if name != lib+"parseFormat" || len(args) != 2 || args[0].Kind != core.KVar {
			return t
		}
		p := parsers[args[0].Name]
		if p == nil {
			return t
		}
		return domains.Call(p, t.Span, args[1])
	})
	return md, added, nil
}

// parsed reads a Parsed (List FValue) value: its fields as printable
// values, and the unread input.
func parsed(r typed.Reader, v domains.Value, span ir.Span) ([]domains.Value, []int64, bool, error) {
	if typed.Ctor(v) == "Fail" {
		return nil, nil, false, nil
	}
	if typed.Ctor(v) != "Done" || len(v.Fields) != 2 {
		return nil, nil, false, domains.Diagnostic(DiagCode, span, "a parse gave %s", v)
	}
	vals, err := r.List(v.Fields[0], span, "parsed fields")
	if err != nil {
		return nil, nil, false, err
	}
	rest, err := r.Ints(v.Fields[1], span, "the unread input")
	return vals, rest, true, err
}

// CheckInverse checks the inverse laws on an example through the
// library's interpreter ("parser-inverse-verify"): the bytes are bytes,
// the format accepts them, printing the parsed fields and the unread
// input reproduces them (print ∘ parse = id on accepted input), and
// parsing the printed fields gives them back (parse ∘ print = id).
func CheckInverse(v *domains.View, e Example, f Format) error {
	if err := f.Check(); err != nil {
		return err
	}
	for _, b := range e.Bytes {
		if b < 0 || b > 255 {
			return domains.Diagnostic(DiagCode, e.Span, "%s: %d is not a byte", e.Decl, b)
		}
	}
	r := typed.Reader{V: v, Code: DiagCode}
	fv := &core.Term{Kind: core.KVar, Name: f.Decl, Span: e.Span}
	input := intList(e.Bytes, e.Span)
	got, ok := v.Eval(typed.Apply(v, lib+"parseFormat", e.Span, fv, input))
	if !ok {
		return domains.Diagnostic(DiagCode, e.Span, "%s: parsing does not evaluate", e.Decl)
	}
	vals, rest, accepted, err := parsed(r, got, e.Span)
	if err != nil {
		return err
	}
	if !accepted {
		return domains.Diagnostic(DiagCode, e.Span, "%s: %s rejects the example %v", e.Decl, f.Name, e.Bytes)
	}
	printed, ok := v.Eval(typed.Apply(v, "std::list::append", e.Span,
		typed.Apply(v, lib+"printFormat", e.Span, fv, valueList(vals, e.Span)), intList(rest, e.Span)))
	if !ok {
		return domains.Diagnostic(DiagCode, e.Span, "%s: printing does not evaluate", e.Decl)
	}
	bs, err := r.Ints(printed, e.Span, "printed bytes")
	if err != nil {
		return err
	}
	if fmt.Sprint(bs) != fmt.Sprint(e.Bytes) {
		return domains.Diagnostic(DiagCode, e.Span, "%s: printing the parsed fields gives %v, not the input %v", e.Decl, bs, e.Bytes)
	}
	again, ok := v.Eval(typed.Apply(v, lib+"parseFormat", e.Span, fv, intList(bs, e.Span)))
	if !ok {
		return domains.Diagnostic(DiagCode, e.Span, "%s: re-parsing does not evaluate", e.Decl)
	}
	vals2, _, ok2, err := parsed(r, again, e.Span)
	if err != nil {
		return err
	}
	if !ok2 || fmt.Sprint(vals2) != fmt.Sprint(vals) {
		return domains.Diagnostic(DiagCode, e.Span, "%s: parsing the printed fields gives %v, not %v", e.Decl, vals2, vals)
	}
	return nil
}

// intList is the CORE term of a constant Int list.
func intList(xs []int64, span ir.Span) *core.Term {
	intT := &core.Term{Kind: core.KCon, Name: "Int", Span: span}
	t := &core.Term{Kind: core.KApp, Span: span, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Nil", Span: span}, intT}}
	for i := len(xs) - 1; i >= 0; i-- {
		lit := &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(xs[i]), Value: uint64(xs[i]), Type: intT, Span: span}
		t = &core.Term{Kind: core.KApp, Span: span, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Cons", Span: span}, intT, lit, t}}
	}
	return t
}

// valueList is the CORE term of a list of evaluated values (constructor
// trees whose terms the evaluator kept).
func valueList(vs []domains.Value, span ir.Span) *core.Term {
	unit := &core.Term{Kind: core.KCon, Name: "Unit", Span: span}
	t := &core.Term{Kind: core.KApp, Span: span, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Nil", Span: span}, unit}}
	for i := len(vs) - 1; i >= 0; i-- {
		t = &core.Term{Kind: core.KApp, Span: span, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Cons", Span: span}, unit, valueTerm(vs[i], span), t}}
	}
	return t
}

// valueTerm rebuilds the term of a constructor value of Int fields and
// Int lists.
func valueTerm(v domains.Value, span ir.Span) *core.Term {
	switch v.Kind {
	case domains.VInt, domains.VNat:
		return &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(v.Int), Value: uint64(v.Int), Span: span,
			Type: &core.Term{Kind: core.KCon, Name: "Int"}}
	case domains.VCtor:
		args := []*core.Term{{Kind: core.KVar, Name: v.Name, Span: span}}
		args = append(args, v.Params...)
		for _, f := range v.Fields {
			args = append(args, valueTerm(f, span))
		}
		if len(args) == 1 {
			return args[0]
		}
		return &core.Term{Kind: core.KApp, Span: span, Args: args}
	}
	return v.Term
}

// ZeroCopy reports, per field, the input bytes a generated parser shares
// with its input instead of copying ("format-zero-copy"): the rest of the
// input is the input list itself; every other field is one machine word.
func (f Format) ZeroCopy() map[string]any {
	out := map[string]any{"rest_shared": f.Rest()}
	words := 0
	for _, x := range f.Fields {
		switch x.Kind {
		case "U8":
			words++
		case "U16":
			words += 2
		}
	}
	out["words_read"] = uint64(words)
	return out
}
