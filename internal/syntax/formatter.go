package syntax

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

// Format renders a CST as canonical HILANG source. The result depends only on the
// tree, never on map iteration or file hashes, so formatting is idempotent.
//
// Comments keep their place: a comment that began a source line is printed
// on its own line before the next declaration, constructor, clause, contract,
// body, match arm or block statement after it, at that line's indentation; a
// comment that followed code on its source line stays at the end of the
// output line holding that code.
func Format(f *File) ([]byte, error) {
	if f == nil {
		return nil, fmt.Errorf("syntax.Format: nil file")
	}
	for _, d := range f.Decls {
		if int(d.Kind) >= declKindCount {
			return nil, fmt.Errorf("syntax.Format: invalid declaration kind %d", d.Kind)
		}
	}
	pr := &printer{comments: f.Comments, src: f.Source}
	for _, attr := range f.Attributes {
		pr.line(0, attr.Span.Lo, formatAttribute(attr))
	}
	level := 0
	if f.Module != "" {
		pr.line(0, f.ModuleSpan.Lo, "module "+f.Module+" where")
		level = 1
	}
	for _, d := range f.Decls {
		pr.decl(d, level)
	}
	pr.b.WriteString(pr.flush(^uint32(0), 0))
	return []byte(pr.b.String()), nil
}

const declKindCount = int(DeclMutual) + 1

// printer accumulates output lines and interleaves the source comments.
type printer struct {
	b        strings.Builder
	comments []Comment
	next     int // first comment not yet printed
	src      []byte
	// tail is the length of b when its last line ends with a trailing
	// comment, which a second comment must not be appended to (it would
	// become part of the first).
	tail int
}

func pad(level int) string {
	if level <= 0 {
		return ""
	}
	return strings.Repeat("    ", level)
}

// line writes one output line for a node starting at source offset lo,
// after the comments that precede it. text must not contain comments.
func (pr *printer) line(level int, lo uint32, text string) {
	pr.begin(level, lo)
	pr.finish(text)
}

// begin starts the output line of a node at source offset lo: the comments
// before the node come first. The caller renders the line's content after
// begin, so comments inside it follow, and ends it with finish.
func (pr *printer) begin(level int, lo uint32) {
	pr.b.WriteString(pr.flush(lo, level))
	if pr.blankBefore(lo) && pr.b.Len() > 0 && !strings.HasSuffix(pr.b.String(), "\n\n") {
		pr.b.WriteByte('\n')
	}
	pr.b.WriteString(pad(level))
}

// blankBefore reports whether offset off begins its source line and the
// line before is blank; the formatter keeps such separating lines.
func (pr *printer) blankBefore(off uint32) bool {
	i := min(int(off), len(pr.src))
	for i > 0 && pr.src[i-1] != '\n' {
		switch pr.src[i-1] {
		case ' ', '\t', '\r', '\f', '\v':
		default:
			return false // off does not begin its line
		}
		i--
	}
	if i == 0 {
		return false
	}
	i-- // the previous line's newline
	for i > 0 && pr.src[i-1] != '\n' {
		switch pr.src[i-1] {
		case ' ', '\t', '\r', '\f', '\v':
			i--
			continue
		}
		return false
	}
	return i > 0
}

func (pr *printer) finish(text string) {
	pr.b.WriteString(text)
	pr.b.WriteByte('\n')
}

// flush returns the comments before source offset lo as output lines at
// level. A comment that followed code on its source line is appended to
// the last output line in the builder when that line holds code and no
// comment yet; otherwise it gets a line of its own.
func (pr *printer) flush(lo uint32, level int) string {
	var out strings.Builder
	for pr.next < len(pr.comments) && pr.comments[pr.next].Span.Lo < lo {
		c := pr.comments[pr.next]
		pr.next++
		text := commentText(c)
		if pr.trailing(c) && out.Len() == 0 {
			if s := pr.b.String(); strings.HasSuffix(s, "\n") && pr.b.Len() != pr.tail {
				pr.b.Reset()
				pr.b.WriteString(s[:len(s)-1] + " " + text + "\n")
				pr.tail = pr.b.Len()
				continue
			}
		}
		if pr.blankBefore(c.Span.Lo) && (out.Len() > 0 || pr.b.Len() > 0 && !strings.HasSuffix(pr.b.String(), "\n\n")) {
			out.WriteByte('\n')
		}
		out.WriteString(pad(level) + text + "\n")
	}
	return out.String()
}

// flushInline returns the comments before lo for a line inside a multi-line
// expression; the first trailing comment ends the line before it, any
// other gets a line of its own.
func (pr *printer) flushInline(lo uint32, level int) (trailing, leading string) {
	for pr.next < len(pr.comments) && pr.comments[pr.next].Span.Lo < lo {
		c := pr.comments[pr.next]
		pr.next++
		if pr.trailing(c) && trailing == "" && leading == "" {
			trailing = " " + commentText(c)
			continue
		}
		if pr.blankBefore(c.Span.Lo) {
			leading += "\n"
		}
		leading += pad(level) + commentText(c) + "\n"
	}
	return trailing, leading
}

// trailing reports whether code precedes c on its source line.
func (pr *printer) trailing(c Comment) bool {
	for i := int(c.Span.Lo) - 1; i >= 0 && i < len(pr.src); i-- {
		switch pr.src[i] {
		case '\n':
			return false
		case ' ', '\t', '\r', '\f', '\v':
			continue
		default:
			return true
		}
	}
	return false
}

func commentText(c Comment) string {
	switch c.Kind {
	case CommentBlock:
		return "/*" + c.Text + "*/"
	case CommentDoc:
		return "///" + c.Text
	case CommentProofNote:
		return "//!" + c.Text
	}
	return "//" + c.Text
}

// newline starts a nested output line at level for a node at lo.
func (pr *printer) newline(lo uint32, level int) string {
	trailing, leading := pr.flushInline(lo, level)
	if pr.blankBefore(lo) {
		leading += "\n"
	}
	return trailing + "\n" + leading + pad(level)
}

func formatAttribute(a Attribute) string {
	var b strings.Builder
	b.WriteString("@[")
	for i, arg := range a.Args {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(arg.Name)
		if len(arg.Values) > 0 {
			b.WriteByte('(')
			for i, v := range arg.Values {
				if i > 0 {
					b.WriteString(", ")
				}
				b.WriteString(attrValue(v))
			}
			b.WriteByte(')')
		}
	}
	b.WriteByte(']')
	return b.String()
}

// attrValue renders an attribute value: a name, keyword or decimal
// integer as written, any other text (a string literal's) quoted.
func attrValue(v string) string {
	if v != "" && strings.Trim(v, "0123456789") == "" {
		return v
	}
	for _, part := range strings.Split(v, "::") {
		for i, r := range part {
			if !unicode.IsLetter(r) && r != '_' && (i == 0 || !unicode.IsDigit(r) && r != '\'') {
				return quoteString(v)
			}
		}
		if part == "" {
			return quoteString(v)
		}
	}
	return v
}

func formatAttributes(attrs []Attribute) string {
	if len(attrs) == 0 {
		return ""
	}
	parts := make([]string, 0, len(attrs))
	for _, a := range attrs {
		parts = append(parts, formatAttribute(a))
	}
	return strings.Join(parts, " ") + " "
}

// methodDefs prints instance method definitions or class default methods.
func (pr *printer) methodDefs(clauses []Clause, level int) {
	for _, c := range clauses {
		pr.begin(level, c.Span.Lo)
		text := c.Name
		for _, p := range c.Patterns {
			text += " " + formatPatternArg(p)
		}
		pr.finish(text + " =" + pr.body(c.Body, level))
	}
}

// theoremStatement renders a theorem's statement: a proposition over terms
// as the formula itself.
func theoremStatement(r *TypeExpr) string {
	if r != nil && r.Kind == TypeRefine && r.Name == "_" && r.Left != nil && r.Left.Name == "Prop" {
		return r.Pred.String()
	}
	return formatType(r)
}

func (pr *printer) decl(d Decl, level int) {
	head := formatAttributes(d.Attributes)
	lo := d.Span.Lo
	switch d.Kind {
	case DeclImport:
		head += "import " + d.Path
		if d.Alias != "" {
			head += " as " + d.Alias
		}
		if d.Hash != "" {
			head += " hash " + quoteString(d.Hash)
		}
		pr.line(level, lo, head)
	case DeclEffect:
		head += "effect " + d.Name + formatBinders(d.Binders) + " {"
		pr.line(level, lo, head)
		for _, op := range d.Ops {
			pr.line(level+1, op.Span.Lo, op.Name+" : "+formatType(op.Type))
		}
		pr.line(level, d.Span.Hi-1, "}")
	case DeclHandler:
		head += "handler "
		for _, m := range d.Modifiers {
			head += m + " "
		}
		head += d.Name + formatBinders(d.Binders)
		switch {
		case d.Path == "interrupt":
			// The built-in interrupt effect is written with its vector
			// in angle brackets, as in a row.
			head += " : interrupt<"
			for i, a := range d.TypeArgs {
				if i > 0 {
					head += ", "
				}
				head += formatTypeArg(&a)
			}
			head += ">"
		case d.Path != "":
			head += " : " + d.Path
			for _, a := range d.TypeArgs {
				head += " " + formatTypeArg(&a)
			}
		}
		pr.line(level, lo, head+" where")
		for _, c := range d.Clauses {
			pr.begin(level+1, c.Span.Lo)
			text := "op " + c.Name
			for _, p := range c.Patterns {
				text += " " + formatPatternArg(p)
			}
			pr.finish(text + " =>" + pr.body(c.Body, level+1))
		}
	case DeclData:
		head += "data " + d.Name + formatBinders(d.Binders)
		if d.Result != nil {
			head += " : " + formatType(d.Result)
		}
		if len(d.Ctors) == 0 {
			// A type without constructors keeps its empty block.
			pr.line(level, lo, head+" where {}")
			break
		}
		pr.line(level, lo, head+" where")
		for _, ctor := range d.Ctors {
			pr.line(level+1, ctor.Span.Lo, ctor.Name+" : "+formatType(ctor.Type))
		}
	case DeclType:
		pr.line(level, lo, head+"type "+d.Name+formatBinders(d.Binders)+" = "+formatType(d.Result))
	case DeclTheorem, DeclLemma:
		head += d.Kind.String() + " " + d.Name + formatBinders(d.Binders)
		pr.begin(level, lo)
		pr.finish(head + " : " + theoremStatement(d.Result) + " := " + pr.proof(d.Proof, level+1))
	case DeclMacro:
		pr.begin(level, lo)
		pr.finish(head + "macro " + d.Name + formatBinders(d.Binders) + " =" + pr.body(d.Body, level))
	case DeclMeasure:
		pr.line(level, lo, head+"measure "+d.Name+" : "+formatType(d.Result))
	case DeclStructure, DeclClass:
		text := head + d.Kind.String() + " " + d.Name + formatBinders(d.Binders)
		for i := range d.Extends {
			if i == 0 {
				text += " extends "
			} else {
				text += ", "
			}
			text += formatType(&d.Extends[i])
		}
		if len(d.Fields) == 0 && len(d.Clauses) == 0 && len(d.Where) == 0 {
			pr.line(level, lo, text+" where {}")
			break
		}
		pr.line(level, lo, text+" where")
		for _, f := range d.Fields {
			pr.line(level+1, f.Span.Lo, f.Name+" : "+formatType(f.Type))
		}
		pr.methodDefs(d.Clauses, level+1)
		for _, law := range d.Where {
			pr.line(level+1, law.Span.Lo, formatAttributes(law.Attributes)+"theorem "+law.Name+formatBinders(law.Binders)+" : "+theoremStatement(law.Result))
		}
	case DeclInstance:
		head += "instance"
		if d.Name != "" {
			head += " " + d.Name
		}
		head += formatBinders(d.Binders) + " : " + formatType(d.Result) + " where"
		if len(d.Clauses) == 0 && len(d.Where) == 0 {
			// Every method takes the class's default, every law its
			// automatic proof.
			pr.line(level, lo, head+" {}")
			break
		}
		pr.line(level, lo, head)
		pr.methodDefs(d.Clauses, level+1)
		for _, law := range d.Where {
			pr.begin(level+1, law.Span.Lo)
			pr.finish("theorem " + law.Name + " := " + pr.proof(law.Proof, level+2))
		}
	case DeclMutual:
		pr.line(level, lo, head+"mutual")
		for _, w := range d.Where {
			pr.decl(w, level+1)
		}
		pr.line(level, d.Span.Hi-1, "end")
	case DeclFn:
		for _, m := range d.Modifiers {
			head += m + " "
		}
		pr.signature(level, lo, head+"fn "+d.Name, d)
		pr.declTail(d, level)
	case DeclProtocol:
		pr.line(level, lo, head+"protocol "+d.Name+" {")
		for _, f := range d.Fields {
			pr.line(level+1, f.Span.Lo, f.Name+" : "+FormatSession(f.Session))
		}
		pr.line(level, d.Span.Hi-1, "}")
	}
}

func (pr *printer) declTail(d Decl, level int) {
	for _, c := range d.Contracts {
		pr.line(level+1, c.Span.Lo, formatContract(c))
	}
	if d.Body != nil {
		pr.begin(level+1, d.Body.Span.Lo)
		pr.finish("=" + pr.body(d.Body, level+1))
	}
}

func formatDeclAnnotations(d Decl) string {
	var b strings.Builder
	if d.Result != nil {
		b.WriteString(" : ")
		b.WriteString(formatType(d.Result))
	}
	if d.Effect != nil {
		b.WriteString(" ! ")
		b.WriteString(formatRow(d.Effect))
	}
	if d.Grade != nil {
		b.WriteString(" [")
		b.WriteString(formatGrade(d.Grade))
		b.WriteByte(']')
	}
	return b.String()
}

// signature prints a function's head, binders and annotations. A binder
// or result type that began its source line keeps a line of its own
// (§1.1: each may start a continuation line), so the comments after each
// stay on its line.
func (pr *printer) signature(level int, lo uint32, head string, d Decl) {
	pr.begin(level, lo)
	var b strings.Builder
	b.WriteString(head)
	for _, bd := range d.Binders {
		if pr.beginsLine(bd.Span.Lo) {
			b.WriteString(pr.newline(bd.Span.Lo, level+2))
		} else {
			b.WriteByte(' ')
		}
		b.WriteString(formatBinder(bd))
	}
	ann := formatDeclAnnotations(d)
	if d.Result != nil {
		if colon, ok := pr.colonBefore(d.Result.Span.Lo); ok && pr.beginsLine(colon) {
			b.WriteString(pr.newline(colon, level+2))
			ann = strings.TrimPrefix(ann, " ")
		}
	}
	b.WriteString(ann)
	pr.finish(b.String())
}

// beginsLine reports whether only blanks precede offset off on its source
// line.
func (pr *printer) beginsLine(off uint32) bool {
	for i := min(int(off), len(pr.src)) - 1; i >= 0; i-- {
		switch pr.src[i] {
		case '\n':
			return true
		case ' ', '\t', '\r', '\f', '\v':
			continue
		}
		return false
	}
	return off > 0
}

// colonBefore is the offset of the `:` that precedes offset off past
// blanks, if any.
func (pr *printer) colonBefore(off uint32) (uint32, bool) {
	for i := min(int(off), len(pr.src)) - 1; i >= 0; i-- {
		switch pr.src[i] {
		case ' ', '\t', '\r', '\n', '\f', '\v':
			continue
		case ':':
			return uint32(i), true
		}
		return 0, false
	}
	return 0, false
}

func formatBinders(bs []Binder) string {
	var b strings.Builder
	for _, bd := range bs {
		b.WriteByte(' ')
		b.WriteString(formatBinder(bd))
	}
	return b.String()
}

func formatBinder(bd Binder) string {
	mult := ""
	if bd.MultGiven {
		mult = multText(bd.Mult) + " "
	}
	switch bd.Kind {
	case BinderImplicit:
		return "{" + mult + bd.Name + " : " + formatType(bd.Type) + "}"
	case BinderInstance:
		if bd.Name == "" {
			return "[" + formatType(bd.Type) + "]"
		}
		return "[" + bd.Name + " : " + formatType(bd.Type) + "]"
	}
	return "(" + mult + bd.Name + " : " + formatType(bd.Type) + ")"
}

func multText(m Mult) string {
	switch m {
	case Erased:
		return "0"
	case Linear:
		return "1"
	default:
		return "ω"
	}
}

func formatType(t *TypeExpr) string {
	if t == nil {
		return "_"
	}
	switch t.Kind {
	case TypeName:
		s := t.Name
		for i := range t.Args {
			s += " " + formatTypeArg(&t.Args[i])
		}
		return s
	case TypeLit:
		return t.Name
	case TypeOp:
		return formatType(t.Left) + " " + t.Name + " " + formatType(t.Right)
	case TypeUniverse:
		if t.Universe == 0 {
			return "Type"
		}
		return fmt.Sprintf("Type %d", t.Universe)
	case TypeProp:
		return "Prop"
	case TypeSProp:
		return "SProp"
	case TypeRefine:
		return "{" + t.Name + " : " + formatType(t.Left) + " | " + t.Pred.String() + "}"
	case TypeArrow, TypeSigma:
		op := " -> "
		switch {
		case t.Kind == TypeSigma:
			op = " ** "
		case t.Name == EffectfulArrow:
			op = " => "
		}
		if len(t.Binders) > 0 {
			return strings.TrimSpace(formatBinders(t.Binders)) + op + formatType(t.Result)
		}
		return formatType(t.Left) + op + formatType(t.Result)
	case TypeForall:
		parts := make([]string, 0, len(t.Binders))
		for _, b := range t.Binders {
			if b.Type != nil && b.Type.Kind == TypeUniverse && b.Type.Universe == 0 {
				parts = append(parts, b.Name)
			} else {
				parts = append(parts, "("+b.Name+" : "+formatType(b.Type)+")")
			}
		}
		return "∀ " + strings.Join(parts, " ") + ". " + formatType(t.Result)
	case TypeMult:
		return multText(t.Mult) + " " + formatType(t.Result)
	case TypeComputation:
		return formatType(t.Left) + " ! " + formatRow(t.Row)
	case TypeGraded:
		return formatType(t.Left) + " [" + formatGrade(t.Grade) + "]"
	case TypeParen:
		return "(" + formatType(t.Result) + ")"
	case TypeCap:
		return formatCap(t.Cap)
	case TypeSess:
		return "sess " + t.Name
	case TypeSum:
		return formatType(t.Left) + " + " + formatType(t.Right)
	case TypeLens:
		return "lens " + formatTypeArg(t.Left) + " " + formatTypeArg(t.Right)
	case TypeApp:
		parts := make([]string, 0, len(t.Args)+1)
		for i := range t.Args {
			parts = append(parts, formatType(&t.Args[i]))
		}
		return t.Name + "<" + strings.Join(parts, ", ") + ">"
	}
	return t.Name
}

// formatTypeArg renders a type in argument position, parenthesized unless
// it is atomic.
func formatTypeArg(t *TypeExpr) string {
	s := formatType(t)
	switch t.Kind {
	case TypeName:
		if len(t.Args) == 0 {
			return s
		}
	case TypeLit, TypeParen, TypeProp, TypeSProp, TypeRefine, TypeCap, TypeApp:
		return s
	case TypeUniverse:
		if t.Universe == 0 {
			return s
		}
	}
	return "(" + s + ")"
}

func formatRow(r *Row) string {
	if r == nil {
		return "{}"
	}
	switch r.Kind {
	case RowEmpty:
		return "∅"
	case RowVar:
		return r.Name
	}
	parts := make([]string, 0, len(r.Items)+1)
	for _, item := range r.Items {
		s := item.Name
		if len(item.Args) > 0 {
			args := make([]string, 0, len(item.Args))
			for i := range item.Args {
				args = append(args, formatType(&item.Args[i]))
			}
			s += "<" + strings.Join(args, ", ") + ">"
		}
		parts = append(parts, s)
	}
	s := "{" + strings.Join(parts, ", ")
	if r.Tail != "" {
		if len(parts) > 0 {
			s += " "
		}
		s += "| " + r.Tail
	}
	return s + "}"
}

func formatGrade(g *GradeExpr) string { return formatGradePrec(g, 0) }

func formatGradePrec(g *GradeExpr, min int) string {
	if g == nil {
		return "0"
	}
	switch g.Kind {
	case GradeInt:
		return strconv.FormatUint(g.Value, 10)
	case GradeVar:
		return g.Name
	case GradeInf:
		return "ω"
	case GradeAdd, GradeMul, GradeSub:
		op, prec := "+", 1
		switch g.Kind {
		case GradeMul:
			op, prec = "*", 2
		case GradeSub:
			op = "-"
		}
		if len(g.Args) == 2 {
			s := formatGradePrec(&g.Args[0], prec) + " " + op + " " + formatGradePrec(&g.Args[1], prec+1)
			if prec < min {
				return "(" + s + ")"
			}
			return s
		}
	case GradeCeil:
		return "⌈" + formatInline(g.Term) + "⌉"
	case GradeMin, GradeMax:
		name := "min"
		if g.Kind == GradeMax {
			name = "max"
		}
		if len(g.Args) == 2 {
			return name + "(" + formatGrade(&g.Args[0]) + ", " + formatGrade(&g.Args[1]) + ")"
		}
	}
	return "0"
}

// formatInline renders an expression that has no comments of its own.
func formatInline(e *Expr) string {
	pr := &printer{}
	return pr.expr(e, 0, 0)
}

func formatContract(c Contract) string {
	head := c.Kind.String()
	switch c.Kind {
	case ContractRequires, ContractEnsures:
		return head + " " + c.Pred.String()
	case ContractDecreases, ContractTerminationBy:
		return head + " " + formatInline(c.Term)
	case ContractDecreasingBy:
		return head + " " + formatTactics(c.Tactics)
	case ContractAllocation, ContractStack:
		return head + " ≤ " + formatGrade(c.Grade)
	case ContractFlow:
		return head + " { " + c.Text + " }"
	case ContractConstantTime:
		return head + "(" + formatInline(c.Term) + ")"
	case ContractProofBudget, ContractSolver:
		return head + " " + c.Text
	default:
		return head
	}
}

func formatTactics(ts []Tactic) string {
	parts := make([]string, 0, len(ts))
	for _, t := range ts {
		s := t.Name
		for _, a := range t.Args {
			s += " " + a
		}
		for i := range t.Terms {
			s += " (" + formatInline(&t.Terms[i]) + ")"
		}
		parts = append(parts, s)
	}
	if len(parts) == 0 {
		return "{ }"
	}
	return "{ " + strings.Join(parts, "; ") + " }"
}

func (pr *printer) proof(p *Proof, level int) string {
	if p == nil {
		return "refl"
	}
	if p.Kind == ProofTerm {
		return pr.expr(p.Term, 0, level)
	}
	return "by " + formatTactics(p.Tactics)
}

func formatPattern(p Pattern) string {
	switch p.Kind {
	case PatternTuple:
		parts := make([]string, 0, len(p.Args))
		for _, a := range p.Args {
			parts = append(parts, formatPattern(a))
		}
		return "(" + strings.Join(parts, ", ") + ")"
	case PatternLiteral:
		switch p.Lit {
		case LitString:
			return quoteString(p.Name)
		case LitChar:
			return quoteChar(p.Name)
		}
		return p.Name
	case PatternWildcard:
		return "_"
	}
	s := p.Name
	for _, a := range p.Args {
		s += " " + formatPatternArg(a)
	}
	return s
}

// formatPatternArg renders a constructor argument, which is atomic.
func formatPatternArg(p Pattern) string {
	s := formatPattern(p)
	if len(p.Args) > 0 && p.Kind != PatternTuple || p.Kind == PatternLiteral && strings.HasPrefix(p.Name, "-") {
		return "(" + s + ")"
	}
	return s
}

// exprPrec is the binding power of an expression as an operand: forms that
// extend as far right as possible are loosest.
func exprPrec(e *Expr) int {
	switch e.Kind {
	case ExprLet, ExprIf, ExprMatch, ExprLambda, ExprBy, ExprRegion, ExprBlock, ExprHandle,
		ExprThrow, ExprDrop, ExprTick, ExprSynchronous, ExprResume, ExprBind, ExprAssume:
		return 1
	case ExprOp:
		if p, ok := infixPrec[e.Name]; ok {
			return p
		}
		return 5
	case ExprUnary, ExprInl, ExprInr, ExprPure:
		return 7
	case ExprApp, ExprAs, ExprCast, ExprPerform:
		return 8
	case ExprType:
		if !isAtomExpr(e) {
			return 8
		}
	}
	return 10
}

// isAtomExpr reports whether e can be an application's function or
// argument without parentheses.
func isAtomExpr(e *Expr) bool {
	switch e.Kind {
	case ExprIdent, ExprLit, ExprTuple, ExprRefl, ExprAtomic, ExprComptime, ExprQuote, ExprField, ExprRecord, ExprTypeArg:
		return true
	case ExprType:
		return e.Type.Kind != TypeUniverse || e.Type.Universe == 0
	}
	return false
}

// expr renders e, parenthesized when it binds looser than min. level is
// the indentation of the output line e starts on; nested lines (match
// arms, block statements) are indented one level deeper.
func (pr *printer) expr(e *Expr, min int, level int) string {
	if e == nil {
		return "()"
	}
	s := pr.exprNode(e, level)
	if exprPrec(e) < min {
		return "(" + s + ")"
	}
	return s
}

func (pr *printer) atom(e *Expr, level int) string {
	if isAtomExpr(e) {
		return pr.exprNode(e, level)
	}
	return "(" + pr.exprNode(e, level) + ")"
}

// body renders the expression after `=`, `=>`, `then`, `else`, `in`, `with`
// or `←`, including the separating space: a block goes on the following
// lines, one statement per line.
func (pr *printer) body(e *Expr, level int) string {
	if isLetChain(e) {
		// A chain of lets goes on the following lines, one let per line.
		var b strings.Builder
		for ; isChainLink(e); e = e.Body {
			b.WriteString(pr.newline(e.Span.Lo, level+1))
			b.WriteString("let " + multPrefix(e.Mult) + e.Name + " = " + pr.expr(e.Value, 0, level+1) + " in")
		}
		b.WriteString(pr.newline(e.Span.Lo, level+1))
		b.WriteString(pr.expr(e, 0, level+1))
		return b.String()
	}
	if e != nil && e.Kind == ExprLet {
		// A let in body position opens a layout block at its column: every
		// line it continues on must lie right of the let. One that spans
		// lines starts its own line, one level deeper, which its nested
		// lines are indented beyond.
		s := pr.expr(e, 0, level+1)
		if strings.Contains(s, "\n") {
			return pr.newline(e.Span.Lo, level+1) + s
		}
		return " " + s
	}
	if e == nil || e.Kind != ExprBlock {
		return " " + pr.expr(e, 0, level)
	}
	var b strings.Builder
	for _, s := range e.Args {
		b.WriteString(pr.newline(s.Span.Lo, level+1))
		b.WriteString(pr.stmt(s, level+1))
	}
	return b.String()
}

func (pr *printer) stmt(s *Expr, level int) string {
	switch {
	case s.Kind == ExprBind:
		return "let " + multPrefix(s.Mult) + s.Name + " ←" + pr.body(s.Value, level)
	case s.Kind == ExprLet && s.Body == nil:
		return "let " + multPrefix(s.Mult) + s.Name + " =" + pr.body(s.Value, level)
	}
	return pr.expr(s, 0, level)
}

func multPrefix(m Mult) string {
	if m == Unrestricted {
		return ""
	}
	return multText(m) + " "
}

func (pr *printer) exprNode(e *Expr, level int) string {
	lo := exprPrec(e)
	switch e.Kind {
	case ExprIdent:
		return e.Name
	case ExprLit:
		switch e.Lit {
		case LitString:
			return quoteString(e.Text)
		case LitChar:
			return quoteChar(e.Text)
		}
		return e.Text
	case ExprApp:
		s := pr.atom(e.Fn, level)
		for _, a := range e.Args {
			s += " " + pr.atom(a, level)
		}
		return s
	case ExprOp:
		s := pr.expr(e.Fn, lo, level) + " " + e.Name
		for _, a := range e.Args {
			s += " " + pr.expr(a, lo+1, level)
		}
		return s
	case ExprLet:
		s := "let " + multPrefix(e.Mult) + e.Name + " =" + pr.body(e.Value, level)
		if e.Value != nil && e.Value.Kind == ExprBlock {
			s += "\n" + pad(level)
		} else {
			s += " "
		}
		return s + "in" + pr.body(e.Body, level)
	case ExprBind:
		return pr.stmt(e, level)
	case ExprIf:
		// An open-ended condition (if, let, match, …) would swallow the
		// `then`: it keeps its parentheses, as a match scrutinee does.
		s := "if " + pr.expr(e.Value, 2, level) + " then" + pr.body(e.Then, level)
		if strings.Contains(s, "\n") {
			s += "\n" + pad(level)
		} else {
			s += " "
		}
		return s + "else" + pr.body(e.Else, level)
	case ExprMatch:
		var b strings.Builder
		// A scrutinee that extends to the right (if, let, match, …) would
		// swallow the `with`: it keeps its parentheses.
		b.WriteString("match " + pr.expr(e.Scrut, 2, level) + " with")
		for _, c := range e.Cases {
			b.WriteString(pr.newline(c.Span.Lo, level+1))
			b.WriteString("|")
			for _, p := range c.Patterns {
				b.WriteString(" " + formatPattern(p))
			}
			b.WriteString(" =>" + pr.body(c.Body, level+1))
		}
		return b.String()
	case ExprBy:
		return "by " + formatTactics(e.Tactics)
	case ExprAtomic, ExprComptime, ExprQuote:
		kw := map[ExprKind]string{ExprAtomic: "atomic", ExprComptime: "comptime", ExprQuote: "quote"}[e.Kind]
		return kw + " " + pr.braces(e.Body, level)
	case ExprUnquote:
		return "unquote " + pr.atom(e.Body, level)
	case ExprHandle:
		return "handle " + pr.expr(e.Value, 2, level) + " with" + pr.body(e.Body, level)
	case ExprPerform:
		parts := make([]string, 0, len(e.Args))
		for _, a := range e.Args {
			parts = append(parts, pr.expr(a, 0, level))
		}
		return "perform " + e.Name + "(" + strings.Join(parts, ", ") + ")"
	case ExprResume:
		value := 0
		if len(e.Args) > 0 {
			value = 2 // an open-ended value would swallow the `with`
		}
		out := "resume " + e.Name + " " + pr.expr(e.Value, value, level)
		if len(e.Args) > 0 {
			parts := make([]string, 0, len(e.Args))
			for _, a := range e.Args {
				parts = append(parts, pr.expr(a, 0, level))
			}
			out += " with " + strings.Join(parts, ", ")
		}
		return out
	case ExprThrow, ExprDrop, ExprTick, ExprSynchronous:
		return e.Kind.String() + " " + pr.expr(e.Body, 0, level)
	case ExprRevoke, ExprConsume:
		return e.Kind.String() + "(" + pr.expr(e.Args[0], 0, level) + ")"
	case ExprRevise:
		return "revise(" + pr.expr(e.Args[0], 0, level) + ", " + formatType(e.Type) + ")"
	case ExprBorrow:
		return "borrow " + e.Name + " in " + pr.braces(e.Body, level)
	case ExprRegion:
		return "region " + e.Name + " where" + pr.body(e.Body, level)
	case ExprAs:
		return "(" + pr.expr(e.Value, 0, level) + " as " + formatType(e.Type) + ")"
	case ExprField:
		return pr.atom(e.Value, level) + "." + e.Name
	case ExprRecord:
		parts := make([]string, 0, len(e.Inits))
		for _, in := range e.Inits {
			parts = append(parts, in.Name+" :="+pr.body(in.Value, level))
		}
		return "{ " + strings.Join(parts, ", ") + " }"
	case ExprCast:
		return pr.expr(e.Value, 8, level) + " ▹ " + formatType(e.Type)
	case ExprTuple:
		parts := make([]string, 0, len(e.Args))
		for _, a := range e.Args {
			parts = append(parts, pr.expr(a, 0, level))
		}
		return "(" + strings.Join(parts, ", ") + ")"
	case ExprInl, ExprInr, ExprPure:
		return e.Kind.String() + " " + pr.expr(e.Value, 8, level)
	case ExprRefl:
		return "refl"
	case ExprType:
		return formatType(e.Type)
	case ExprTypeArg:
		return "@" + formatTypeArg(e.Type)
	case ExprAssume:
		return "assume " + e.Pred.String()
	case ExprUnary:
		inner := pr.expr(e.Value, 8, level)
		if e.Name != "-" || strings.HasPrefix(inner, "-") {
			return e.Name + " " + inner
		}
		return e.Name + inner
	case ExprBlock:
		return pr.body(e, level)
	case ExprLambda:
		return "fn" + formatBinders(e.Binders) + " =>" + pr.body(e.Body, level)
	}
	return e.Name
}

// braces renders the braced body of atomic, comptime, quote and borrow.
func (pr *printer) braces(e *Expr, level int) string {
	if e == nil || e.Kind != ExprBlock {
		return "{ " + pr.expr(e, 0, level) + " }"
	}
	return "{" + pr.body(e, level) + "\n" + pad(level) + "}"
}

func quoteString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '\\':
			b.WriteString("\\\\")
		case '"':
			b.WriteString("\\\"")
		case '\n':
			b.WriteString("\\n")
		case '\t':
			b.WriteString("\\t")
		case '\r':
			b.WriteString("\\r")
		case 0:
			b.WriteString("\\0")
		default:
			if r < 0x20 || r == 0x7f {
				fmt.Fprintf(&b, "\\u%04X", r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

func quoteChar(s string) string {
	if len([]rune(s)) == 1 {
		r := []rune(s)[0]
		q := quoteString(string(r))
		if r == '\'' {
			return `'\''`
		}
		return "'" + strings.ReplaceAll(q[1:len(q)-1], `\"`, `"`) + "'"
	}
	return "'" + s + "'"
}

// isChainLink reports whether e is a let-in whose value fits on its line.
func isChainLink(e *Expr) bool {
	return e != nil && e.Kind == ExprLet && e.Body != nil && e.Value != nil && e.Value.Kind != ExprBlock
}

// isLetChain reports whether e is a let-in whose body is another let-in.
func isLetChain(e *Expr) bool { return isChainLink(e) && isChainLink(e.Body) }
