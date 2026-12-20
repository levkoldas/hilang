package dap

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"strconv"
	"strings"

	"hilang/internal/hash"
	"hilang/internal/syntax"
)

// The debugger evaluates HILANG expressions over a stopped frame's
// variables: the evaluate request (watch, hover and the debug console),
// breakpoint conditions and hit conditions, log messages and the values
// setVariable assigns. An expression is arithmetic (checked, and wrapping
// with +% -% *%), comparison and logic over Int, Nat, Bool, Char, Float
// and String values, with literals, the frame's variables, `if` and
// parentheses. The C spellings == != <= >= are accepted for = ≠ ≤ ≥.

type vkind uint8

const (
	vInt vkind = iota
	vBool
	vFloat
	vChar
	vString
	vWord // a value of another type: its machine word
)

// dval is a value of the debugger's evaluator.
type dval struct {
	kind vkind
	i    int64 // Int, Nat, Char; the word of vWord
	f    float64
	b    bool
	s    string
	typ  string // the HILANG type of a vWord
}

func (v dval) String() string {
	switch v.kind {
	case vInt:
		return strconv.FormatInt(v.i, 10)
	case vBool:
		return strconv.FormatBool(v.b)
	case vFloat:
		return strconv.FormatFloat(v.f, 'g', -1, 64)
	case vChar:
		return strconv.QuoteRune(rune(v.i))
	case vString:
		return strconv.Quote(v.s)
	}
	return fmt.Sprintf("%#x", uint64(v.i))
}

// typeName is the HILANG type of v.
func (v dval) typeName() string {
	switch v.kind {
	case vInt:
		return "Int"
	case vBool:
		return "Bool"
	case vFloat:
		return "Float"
	case vChar:
		return "Char"
	case vString:
		return "String"
	}
	return v.typ
}

// wordValue is the value a machine word of type typ represents; str reads
// the bytes of a String.
func wordValue(w uint64, typ string, str func(uint64) (string, error)) (dval, error) {
	switch baseType(typ) {
	case "", "Int", "Nat":
		return dval{kind: vInt, i: int64(w)}, nil
	case "Bool":
		if w > 1 {
			return dval{}, fmt.Errorf("%#x is not a Bool", w)
		}
		return dval{kind: vBool, b: w == 1}, nil
	case "Char":
		return dval{kind: vChar, i: int64(w)}, nil
	case "Float":
		return dval{kind: vFloat, f: math.Float64frombits(w)}, nil
	case "String":
		if str == nil {
			return dval{kind: vWord, i: int64(w), typ: typ}, nil
		}
		s, err := str(w)
		if err != nil {
			return dval{}, err
		}
		return dval{kind: vString, s: s}, nil
	}
	return dval{kind: vWord, i: int64(w), typ: typ}, nil
}

// word is the machine word of v as a value of type typ.
func (v dval) word(typ string) (uint64, error) {
	want := baseType(typ)
	switch {
	case v.kind == vInt && (want == "" || want == "Int"):
		return uint64(v.i), nil
	case v.kind == vInt && want == "Nat":
		if v.i < 0 {
			return 0, fmt.Errorf("%d is not a Nat", v.i)
		}
		return uint64(v.i), nil
	case v.kind == vBool && want == "Bool":
		if v.b {
			return 1, nil
		}
		return 0, nil
	case v.kind == vChar && want == "Char":
		return uint64(v.i), nil
	case v.kind == vFloat && want == "Float":
		return math.Float64bits(v.f), nil
	}
	return 0, fmt.Errorf("cannot store a %s in a variable of type %s", v.typeName(), typ)
}

// cSpellings maps the C operator spellings to HILANG's.
var cSpellings = strings.NewReplacer("==", "=", "!=", "≠", "<=", "≤", ">=", "≥")

// parseExpr parses expr as a HILANG expression.
func parseExpr(expr string) (*syntax.Expr, error) {
	// Respell the C operators outside string and character literals.
	var b strings.Builder
	for i := 0; i < len(expr); {
		if q := expr[i]; q == '"' || q == '\'' {
			j := i + 1
			for j < len(expr) && expr[j] != q {
				if expr[j] == '\\' {
					j++
				}
				j++
			}
			j = min(j+1, len(expr))
			b.WriteString(expr[i:j])
			i = j
			continue
		}
		j := strings.IndexAny(expr[i:], "\"'")
		if j < 0 {
			j = len(expr) - i
		}
		b.WriteString(cSpellings.Replace(expr[i : i+j]))
		i += j
	}
	src := []byte("module dap::eval where\n  fn it : Int = " + b.String() + "\n")
	f, err := syntax.Parse(src, hash.Bytes(src))
	if err != nil {
		if errs := syntax.Errors(err); len(errs) > 0 {
			return nil, fmt.Errorf("%q: %s", expr, errs[0].Message)
		}
		return nil, fmt.Errorf("%q: %w", expr, err)
	}
	if len(f.Decls) != 1 || f.Decls[0].Body == nil {
		return nil, fmt.Errorf("%q is not an expression", expr)
	}
	return f.Decls[0].Body, nil
}

// scopeOf resolves a variable of the frame.
type scopeOf func(name string) (dval, bool, error)

// evalString parses and evaluates expr in scope.
func evalString(expr string, scope scopeOf) (dval, error) {
	e, err := parseExpr(expr)
	if err != nil {
		return dval{}, err
	}
	return eval(e, scope)
}

var errOverflow = errors.New("integer overflow")

func eval(e *syntax.Expr, scope scopeOf) (dval, error) {
	switch e.Kind {
	case syntax.ExprLit:
		return literal(e)
	case syntax.ExprIdent:
		v, ok, err := scope(e.Name)
		if err != nil {
			return dval{}, fmt.Errorf("%s: %w", e.Name, err)
		}
		if !ok {
			return dval{}, fmt.Errorf("%s is not a variable of the frame", e.Name)
		}
		return v, nil
	case syntax.ExprTuple:
		if len(e.Args) == 1 {
			return eval(e.Args[0], scope)
		}
	case syntax.ExprBlock:
		if len(e.Args) == 1 {
			return eval(e.Args[0], scope)
		}
	case syntax.ExprIf:
		c, err := evalBool(e.Value, scope)
		if err != nil {
			return dval{}, err
		}
		if c {
			return eval(e.Then, scope)
		}
		return eval(e.Else, scope)
	case syntax.ExprUnary:
		v, err := eval(e.Value, scope)
		if err != nil {
			return dval{}, err
		}
		switch {
		case e.Name == "-" && v.kind == vInt:
			if v.i == math.MinInt64 {
				return dval{}, errOverflow
			}
			return dval{kind: vInt, i: -v.i}, nil
		case e.Name == "-" && v.kind == vFloat:
			return dval{kind: vFloat, f: -v.f}, nil
		case (e.Name == "¬" || e.Name == "!") && v.kind == vBool:
			return dval{kind: vBool, b: !v.b}, nil
		}
		return dval{}, fmt.Errorf("%s does not apply to a %s", e.Name, v.typeName())
	case syntax.ExprOp:
		return binaryOp(e, scope)
	}
	return dval{}, fmt.Errorf("the debugger does not evaluate a %s expression: it evaluates arithmetic, comparisons and logic over the frame's variables", e.Kind)
}

func evalBool(e *syntax.Expr, scope scopeOf) (bool, error) {
	v, err := eval(e, scope)
	if err != nil {
		return false, err
	}
	if v.kind != vBool {
		return false, fmt.Errorf("%s is a %s, not a Bool", v, v.typeName())
	}
	return v.b, nil
}

func literal(e *syntax.Expr) (dval, error) {
	switch e.Lit {
	case syntax.LitInt:
		text := strings.ReplaceAll(e.Text, "_", "")
		if text == "" {
			text = strings.ReplaceAll(e.Name, "_", "")
		}
		n, err := strconv.ParseInt(text, 0, 64)
		if err != nil {
			return dval{}, fmt.Errorf("integer literal %s: %w", text, err)
		}
		return dval{kind: vInt, i: n}, nil
	case syntax.LitFloat:
		x, err := strconv.ParseFloat(strings.ReplaceAll(e.Text, "_", ""), 64)
		if err != nil {
			return dval{}, err
		}
		return dval{kind: vFloat, f: x}, nil
	case syntax.LitBool:
		return dval{kind: vBool, b: e.Text == "true" || e.Name == "true"}, nil
	case syntax.LitString:
		return dval{kind: vString, s: e.Text}, nil
	case syntax.LitChar:
		r := []rune(e.Text)
		if len(r) != 1 {
			return dval{}, fmt.Errorf("character literal %q", e.Text)
		}
		return dval{kind: vChar, i: int64(r[0])}, nil
	}
	return dval{}, fmt.Errorf("unsupported literal %q", e.Text)
}

func binaryOp(e *syntax.Expr, scope scopeOf) (dval, error) {
	op := e.Name
	if len(e.Args) != 1 {
		return dval{}, fmt.Errorf("malformed %s", op)
	}
	switch op {
	case "&&", "∧", "||", "∨", "=>":
		l, err := evalBool(e.Fn, scope)
		if err != nil {
			return dval{}, err
		}
		switch {
		case (op == "&&" || op == "∧") && !l, (op == "||" || op == "∨") && l:
			return dval{kind: vBool, b: l}, nil
		case op == "=>" && !l:
			return dval{kind: vBool, b: true}, nil
		}
		r, err := evalBool(e.Args[0], scope)
		return dval{kind: vBool, b: r}, err
	}
	l, err := eval(e.Fn, scope)
	if err != nil {
		return dval{}, err
	}
	r, err := eval(e.Args[0], scope)
	if err != nil {
		return dval{}, err
	}
	if op == "≡" {
		op = "="
	}
	switch op {
	case "=", "≠":
		eq, err := equal(l, r)
		if err != nil {
			return dval{}, err
		}
		return dval{kind: vBool, b: eq == (op == "=")}, nil
	case "<", "≤", ">", "≥":
		c, err := compare(l, r)
		if err != nil {
			return dval{}, err
		}
		b := map[string]bool{"<": c < 0, "≤": c <= 0, ">": c > 0, "≥": c >= 0}[op]
		return dval{kind: vBool, b: b}, nil
	case "++":
		if l.kind == vString && r.kind == vString {
			return dval{kind: vString, s: l.s + r.s}, nil
		}
	}
	switch {
	case l.kind == vInt && r.kind == vInt:
		n, err := intOp(op, l.i, r.i)
		return dval{kind: vInt, i: n}, err
	case l.kind == vFloat && r.kind == vFloat:
		switch op {
		case "+":
			return dval{kind: vFloat, f: l.f + r.f}, nil
		case "-":
			return dval{kind: vFloat, f: l.f - r.f}, nil
		case "*":
			return dval{kind: vFloat, f: l.f * r.f}, nil
		case "/":
			return dval{kind: vFloat, f: l.f / r.f}, nil
		case "**":
			return dval{kind: vFloat, f: math.Pow(l.f, r.f)}, nil
		}
	}
	return dval{}, fmt.Errorf("%s does not apply to a %s and a %s", op, l.typeName(), r.typeName())
}

func intOp(op string, a, b int64) (int64, error) {
	switch op {
	case "+%":
		return a + b, nil
	case "-%":
		return a - b, nil
	case "*%":
		return a * b, nil
	case "+":
		s := a + b
		if (s > a) != (b > 0) {
			return 0, errOverflow
		}
		return s, nil
	case "-":
		d := a - b
		if (d < a) != (b > 0) {
			return 0, errOverflow
		}
		return d, nil
	case "*":
		hi, lo := bits.Mul64(uint64(abs(a)), uint64(abs(b)))
		neg := (a < 0) != (b < 0)
		if hi != 0 || lo > math.MaxInt64 && !(neg && lo == 1<<63) {
			return 0, errOverflow
		}
		if neg {
			return -int64(lo), nil
		}
		return int64(lo), nil
	case "/", "%":
		if b == 0 {
			return 0, errors.New("division by zero")
		}
		if a == math.MinInt64 && b == -1 {
			if op == "%" {
				return 0, nil
			}
			return 0, errOverflow
		}
		if op == "/" {
			return a / b, nil
		}
		return a % b, nil
	case "**":
		if b < 0 {
			return 0, errors.New("negative exponent")
		}
		r := int64(1)
		for range b {
			var err error
			if r, err = intOp("*", r, a); err != nil {
				return 0, err
			}
		}
		return r, nil
	case "<<", ">>":
		if b < 0 || b > 63 {
			return 0, fmt.Errorf("shift by %d", b)
		}
		if op == "<<" {
			return a << b, nil
		}
		return a >> b, nil
	case "&":
		return a & b, nil
	case "^":
		return a ^ b, nil
	}
	return 0, fmt.Errorf("%s does not apply to Int", op)
}

func abs(n int64) int64 {
	if n < 0 {
		return -n
	}
	return n
}

func equal(l, r dval) (bool, error) {
	if l.kind != r.kind {
		return false, fmt.Errorf("cannot compare a %s with a %s", l.typeName(), r.typeName())
	}
	switch l.kind {
	case vBool:
		return l.b == r.b, nil
	case vFloat:
		return l.f == r.f, nil
	case vString:
		return l.s == r.s, nil
	case vWord:
		if l.typ != r.typ {
			return false, fmt.Errorf("cannot compare a %s with a %s", l.typ, r.typ)
		}
	}
	return l.i == r.i, nil
}

func compare(l, r dval) (int, error) {
	if l.kind != r.kind {
		return 0, fmt.Errorf("cannot order a %s and a %s", l.typeName(), r.typeName())
	}
	switch l.kind {
	case vInt, vChar:
		return cmpOrdered(l.i, r.i), nil
	case vFloat:
		return cmpOrdered(l.f, r.f), nil
	case vString:
		return strings.Compare(l.s, r.s), nil
	}
	return 0, fmt.Errorf("a %s is not ordered", l.typeName())
}

func cmpOrdered[T int64 | float64](a, b T) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// hitCondition is a breakpoint's hit condition: stop at the n-th hit
// ("n", "= n", "== n"), from it on (">= n", "> n" from the next), or at
// every n-th hit ("% n").
type hitCondition struct {
	op string
	n  int
}

func parseHitCondition(s string) (*hitCondition, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, nil
	}
	op := "="
	for _, p := range []string{">=", "==", ">", "=", "%"} {
		if rest, ok := strings.CutPrefix(s, p); ok {
			op, s = p, strings.TrimSpace(rest)
			break
		}
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < 1 {
		return nil, fmt.Errorf("hit condition %q: expected a positive count, optionally after =, >, >= or %%", s)
	}
	if op == "==" {
		op = "="
	}
	return &hitCondition{op: op, n: n}, nil
}

func (h *hitCondition) holds(hits int) bool {
	switch h.op {
	case ">=":
		return hits >= h.n
	case ">":
		return hits > h.n
	case "%":
		return hits%h.n == 0
	}
	return hits == h.n
}

// logTemplate is a log point's message: text with {expression} parts.
type logTemplate struct {
	text  []string // the text before each expression, and after the last
	exprs []*syntax.Expr
}

func parseLogMessage(msg string) (*logTemplate, error) {
	t := &logTemplate{}
	var b strings.Builder
	for i := 0; i < len(msg); i++ {
		switch c := msg[i]; {
		case c == '{' && i+1 < len(msg) && msg[i+1] == '{', c == '}' && i+1 < len(msg) && msg[i+1] == '}':
			b.WriteByte(c)
			i++
		case c == '{':
			end := strings.IndexByte(msg[i:], '}')
			if end < 0 {
				return nil, fmt.Errorf("log message %q: unclosed {", msg)
			}
			e, err := parseExpr(msg[i+1 : i+end])
			if err != nil {
				return nil, err
			}
			t.text = append(t.text, b.String())
			t.exprs = append(t.exprs, e)
			b.Reset()
			i += end
		default:
			b.WriteByte(c)
		}
	}
	t.text = append(t.text, b.String())
	return t, nil
}

// render interpolates the values of the expressions; one that fails to
// evaluate shows its error.
func (t *logTemplate) render(scope scopeOf) string {
	var b strings.Builder
	for i, e := range t.exprs {
		b.WriteString(t.text[i])
		v, err := eval(e, scope)
		if err != nil {
			b.WriteString("<" + err.Error() + ">")
			continue
		}
		if v.kind == vString {
			b.WriteString(v.s)
		} else {
			b.WriteString(v.String())
		}
	}
	b.WriteString(t.text[len(t.text)-1])
	return b.String()
}
