package core

import (
	"fmt"
	"strconv"
	"unicode/utf8"

	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// comptimeFuel bounds compile-time evaluation steps; exhausting it is an
// error, so every build terminates and is deterministic.
const comptimeFuel = 1 << 20

// comptimeDepth bounds the nesting of compile-time calls.
const comptimeDepth = 10000

// `comptime { e }` evaluates e when the module is elaborated, in a
// deterministic sandbox: e must be closed (it may call the module's and
// its imports' functions declared before it), pure (perform is rejected)
// and finish within comptimeFuel steps. Integer arithmetic is checked
// (overflow and division by zero are errors). The value — an integer,
// boolean, character or string, a constructor of a data type applied to
// values, a tuple, a sum injection or () — is quoted back as source and
// elaborated at e's type, so the literal replaces the expression in the
// CORE module and is part of its content-addressed build key. A function
// or type is not a compile-time result.
func (e *elaborator) comptime(k *kenv, x *syntax.Expr) (*Term, error) {
	inner, err := e.inferExpr(k, x.Body)
	if err != nil {
		return nil, err
	}
	ev := &ctEval{e: e, fuel: comptimeFuel}
	v, err := ev.eval(inner, nil, 0)
	if err != nil {
		return nil, typeError(x.Span, "%v", err)
	}
	quoted, err := ev.quote(v, x.Span)
	if err != nil {
		return nil, typeError(x.Span, "%v", err)
	}
	return e.checkExpr(k, quoted, inner.Type)
}

type ctKind uint8

const (
	ctInt ctKind = iota
	ctBool
	ctChar
	ctString
	ctUnit
	ctCtor    // name applied to args (all of them: parameters first)
	ctTuple   // args
	ctInl     // args[0]
	ctInr     // args[0]
	ctClosure // a λ: its binders from index bind, body and environment
	ctFn      // a declared function or builtin name, partially applied to args
	ctType    // a type argument: erased by evaluation
)

type ctValue struct {
	kind ctKind
	n    int64
	s    string
	name string
	args []*ctValue
	// closures
	lam  *Term
	bind int
	env  *ctEnv
}

type ctEnv struct {
	name   string
	val    *ctValue
	parent *ctEnv
}

func (env *ctEnv) lookup(name string) (*ctValue, bool) {
	for b := env; b != nil; b = b.parent {
		if b.name == name {
			return b.val, true
		}
	}
	return nil, false
}

type ctEval struct {
	e    *elaborator
	fuel int
}

func ctBoolOf(c bool) *ctValue {
	if c {
		return &ctValue{kind: ctBool, n: 1}
	}
	return &ctValue{kind: ctBool}
}

func (ev *ctEval) eval(t *Term, env *ctEnv, depth int) (*ctValue, error) {
	if ev.fuel--; ev.fuel < 0 {
		return nil, fmt.Errorf("comptime evaluation exceeded %d steps", comptimeFuel)
	}
	if depth > comptimeDepth {
		return nil, fmt.Errorf("comptime recursion deeper than %d", comptimeDepth)
	}
	if t.IsType() {
		return &ctValue{kind: ctType}, nil
	}
	switch t.Kind {
	case KLit:
		switch t.Name {
		case "int", "nat":
			n, err := strconv.ParseInt(t.Text, 0, 64)
			if err != nil {
				n = int64(t.Value)
			}
			return &ctValue{kind: ctInt, n: n}, nil
		case "bool":
			return ctBoolOf(t.Text == "true"), nil
		case "char":
			return &ctValue{kind: ctChar, n: int64(t.Value)}, nil
		case "string":
			return &ctValue{kind: ctString, s: t.Text}, nil
		}
		return nil, fmt.Errorf("comptime cannot evaluate %s literals", t.Name)
	case KUnit:
		return &ctValue{kind: ctUnit}, nil
	case KVar:
		if v, ok := env.lookup(t.Name); ok {
			return v, nil
		}
		return ev.global(t.Name, depth)
	case KLam:
		if len(t.Binds) == 0 || len(t.Args) != 1 {
			break
		}
		return &ctValue{kind: ctClosure, lam: t, env: env}, nil
	case KApp:
		if len(t.Args) == 0 {
			break
		}
		f, err := ev.eval(t.Args[0], env, depth+1)
		if err != nil {
			return nil, err
		}
		for _, a := range t.Args[1:] {
			v, err := ev.eval(a, env, depth+1)
			if err != nil {
				return nil, err
			}
			if f, err = ev.apply(f, v, depth); err != nil {
				return nil, err
			}
		}
		return f, nil
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) != 1 {
			break
		}
		v, err := ev.eval(t.Args[0], env, depth+1)
		if err != nil {
			return nil, err
		}
		return ev.eval(t.Args[1], &ctEnv{name: t.Binds[0].Name, val: v, parent: env}, depth+1)
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		c, err := ev.eval(t.Args[0], env, depth+1)
		if err != nil {
			return nil, err
		}
		if c.kind != ctBool {
			return nil, fmt.Errorf("comptime condition is not a boolean")
		}
		if c.n != 0 {
			return ev.eval(t.Args[1], env, depth+1)
		}
		return ev.eval(t.Args[2], env, depth+1)
	case KMatch:
		if len(t.Args) == 0 {
			break
		}
		s, err := ev.eval(t.Args[0], env, depth+1)
		if err != nil {
			return nil, err
		}
		for _, c := range t.Cases {
			if inner, ok := ev.match(c.Pattern, s, env); ok {
				return ev.eval(c.Body, inner, depth+1)
			}
		}
		return nil, fmt.Errorf("comptime match has no case for the value")
	case KProd:
		out := &ctValue{kind: ctTuple}
		for _, a := range t.Args {
			v, err := ev.eval(a, env, depth+1)
			if err != nil {
				return nil, err
			}
			out.args = append(out.args, v)
		}
		return out, nil
	case KProj:
		if len(t.Args) != 1 {
			break
		}
		v, err := ev.eval(t.Args[0], env, depth+1)
		if err != nil {
			return nil, err
		}
		if v.kind == ctTuple && t.Value >= 1 && int(t.Value) <= len(v.args) {
			return v.args[t.Value-1], nil
		}
		return nil, fmt.Errorf("comptime projection .%d of a value that is not a tuple of that size", t.Value)
	case KInl, KInr:
		if len(t.Args) != 1 {
			break
		}
		v, err := ev.eval(t.Args[0], env, depth+1)
		if err != nil {
			return nil, err
		}
		kind := ctInl
		if t.Kind == KInr {
			kind = ctInr
		}
		return &ctValue{kind: kind, args: []*ctValue{v}}, nil
	case KCast:
		if len(t.Args) == 0 {
			break
		}
		return ev.eval(t.Args[0], env, depth+1)
	case KPrim:
		args := make([]*ctValue, len(t.Args))
		for i, a := range t.Args {
			v, err := ev.eval(a, env, depth+1)
			if err != nil {
				return nil, err
			}
			args[i] = v
		}
		return ctPrim(t.Name, args)
	case KPerform:
		return nil, fmt.Errorf("comptime code is pure: it cannot perform %s", t.Name)
	}
	return nil, fmt.Errorf("comptime cannot evaluate a %s term", t.Kind)
}

// global is a constructor, a declared function (a constant is evaluated)
// or a builtin.
func (ev *ctEval) global(name string, depth int) (*ctValue, error) {
	if _, ok := ev.e.ctors[name]; ok {
		return &ctValue{kind: ctCtor, name: name}, nil
	}
	if d := ev.e.decls[name]; d != nil && d.Body != nil {
		if len(d.Params) == 0 {
			return ev.eval(d.Body, nil, depth+1)
		}
		return &ctValue{kind: ctFn, name: name}, nil
	}
	if _, ok := ctBuiltinArity[name]; ok {
		return &ctValue{kind: ctFn, name: name}, nil
	}
	return nil, fmt.Errorf("comptime code must be closed: %s is not a compile-time value (a function declared later, or without a body?)", name)
}

func (ev *ctEval) apply(f, a *ctValue, depth int) (*ctValue, error) {
	switch f.kind {
	case ctCtor:
		return &ctValue{kind: ctCtor, name: f.name, args: append(append([]*ctValue(nil), f.args...), a)}, nil
	case ctClosure:
		env := &ctEnv{name: f.lam.Binds[f.bind].Name, val: a, parent: f.env}
		if f.bind+1 < len(f.lam.Binds) {
			return &ctValue{kind: ctClosure, lam: f.lam, bind: f.bind + 1, env: env}, nil
		}
		return ev.eval(f.lam.Args[0], env, depth+1)
	case ctFn:
		args := append(append([]*ctValue(nil), f.args...), a)
		if d := ev.e.decls[f.name]; d != nil {
			if len(args) < len(d.Params) {
				return &ctValue{kind: ctFn, name: f.name, args: args}, nil
			}
			var env *ctEnv
			for i, p := range d.Params {
				env = &ctEnv{name: p.Name, val: args[i], parent: env}
			}
			return ev.eval(d.Body, env, depth+1)
		}
		if len(args) < ctBuiltinArity[f.name] {
			return &ctValue{kind: ctFn, name: f.name, args: args}, nil
		}
		return ctBuiltin(f.name, args)
	case ctType:
		return f, nil
	}
	return nil, fmt.Errorf("comptime cannot apply a value that is not a function")
}

// match decides a pattern against a value, extending env with its
// variables.
func (ev *ctEval) match(p *Pattern, v *ctValue, env *ctEnv) (*ctEnv, bool) {
	if p == nil {
		return env, true
	}
	switch p.Kind {
	case PatWildcard:
		return env, true
	case PatVar:
		return &ctEnv{name: p.Name, val: v, parent: env}, true
	case PatLiteral:
		switch v.kind {
		case ctBool:
			return env, (p.Lit == "true") == (v.n != 0)
		case ctInt:
			n, err := strconv.ParseInt(p.Lit, 0, 64)
			return env, err == nil && n == v.n
		case ctString:
			return env, p.Lit == v.s
		case ctChar:
			r, _ := utf8.DecodeRuneInString(p.Lit)
			return env, int64(r) == v.n
		}
		return env, false
	case PatCtor:
		if v.kind == ctUnit {
			return env, len(p.Args) == 0
		}
		if v.kind != ctCtor || v.name != p.Name {
			return env, false
		}
		args := v.args
		if info := ev.e.ctorInfo[p.Name]; info != nil && len(info.params) <= len(args) {
			args = args[len(info.params):] // the data type's parameters are not bound by the pattern
		}
		if len(args) != len(p.Args) {
			return env, false
		}
		for i, a := range p.Args {
			var ok bool
			if env, ok = ev.match(a, args[i], env); !ok {
				return env, false
			}
		}
		return env, true
	case PatInl, PatInr:
		want := ctInl
		if p.Kind == PatInr {
			want = ctInr
		}
		if v.kind != want {
			return env, false
		}
		if len(p.Args) == 0 {
			return env, true
		}
		return ev.match(p.Args[0], v.args[0], env)
	case PatTuple:
		if v.kind != ctTuple || len(v.args) != len(p.Args) {
			return env, false
		}
		for i, a := range p.Args {
			var ok bool
			if env, ok = ev.match(a, v.args[i], env); !ok {
				return env, false
			}
		}
		return env, true
	}
	return env, false
}

// ctEqual is structural equality of first-order values.
func ctEqual(a, b *ctValue) bool {
	if a.kind != b.kind || a.n != b.n || a.s != b.s || a.name != b.name || len(a.args) != len(b.args) {
		return false
	}
	switch a.kind {
	case ctClosure, ctFn:
		return false
	}
	for i := range a.args {
		if !ctEqual(a.args[i], b.args[i]) {
			return false
		}
	}
	return true
}

func ctPrim(op string, args []*ctValue) (*ctValue, error) {
	if len(args) != 2 {
		return nil, fmt.Errorf("comptime cannot evaluate operator %s", op)
	}
	a, b := args[0], args[1]
	switch op {
	case "=", "==", "≡":
		return ctBoolOf(ctEqual(a, b)), nil
	case "≠", "!=":
		return ctBoolOf(!ctEqual(a, b)), nil
	case "++":
		if a.kind == ctString && b.kind == ctString {
			return &ctValue{kind: ctString, s: a.s + b.s}, nil
		}
	}
	if a.kind == ctBool && b.kind == ctBool {
		switch op {
		case "∧", "&&":
			return ctBoolOf(a.n != 0 && b.n != 0), nil
		case "∨", "||":
			return ctBoolOf(a.n != 0 || b.n != 0), nil
		}
	}
	if (a.kind != ctInt || b.kind != ctInt) && (a.kind != ctChar || b.kind != ctChar) {
		return nil, fmt.Errorf("comptime cannot evaluate operator %s on these operands", op)
	}
	x, y := a.n, b.n
	switch op {
	case "<":
		return ctBoolOf(x < y), nil
	case "≤", "<=":
		return ctBoolOf(x <= y), nil
	case ">":
		return ctBoolOf(x > y), nil
	case "≥", ">=":
		return ctBoolOf(x >= y), nil
	}
	if a.kind != ctInt {
		return nil, fmt.Errorf("comptime cannot evaluate operator %s on characters", op)
	}
	checked := func(r int64, ok bool) (*ctValue, error) {
		if !ok {
			return nil, fmt.Errorf("comptime overflow in %d %s %d", x, op, y)
		}
		return &ctValue{kind: ctInt, n: r}, nil
	}
	switch op {
	case "+":
		return checked(addInt(x, y))
	case "-":
		r := x - y
		return checked(r, (x^y)&(x^r) >= 0)
	case "*":
		return checked(mulInt(x, y))
	case "/", "%":
		if y == 0 {
			return nil, fmt.Errorf("comptime division by zero")
		}
		if x == -1<<63 && y == -1 {
			return nil, fmt.Errorf("comptime overflow in %d %s %d", x, op, y)
		}
		if op == "/" {
			return &ctValue{kind: ctInt, n: x / y}, nil
		}
		return &ctValue{kind: ctInt, n: x % y}, nil
	case "+%":
		return &ctValue{kind: ctInt, n: x + y}, nil
	case "-%":
		return &ctValue{kind: ctInt, n: x - y}, nil
	case "*%":
		return &ctValue{kind: ctInt, n: x * y}, nil
	}
	return nil, fmt.Errorf("comptime cannot evaluate operator %s", op)
}

// ctBuiltinArity lists the builtins compile-time code may call.
var ctBuiltinArity = map[string]int{
	"string_len": 1, "string_byte": 2, "string_concat": 2, "string_slice": 3, "string_eq": 2,
	"char_code": 1, "char_of_code": 1,
}

func ctBuiltin(name string, args []*ctValue) (*ctValue, error) {
	switch name {
	case "string_len":
		return &ctValue{kind: ctInt, n: int64(len(args[0].s))}, nil
	case "string_byte":
		s, i := args[0].s, args[1].n
		if i < 0 || i >= int64(len(s)) {
			return nil, fmt.Errorf("comptime string_byte index %d out of range [0, %d)", i, len(s))
		}
		return &ctValue{kind: ctInt, n: int64(s[i])}, nil
	case "string_concat":
		return &ctValue{kind: ctString, s: args[0].s + args[1].s}, nil
	case "string_slice":
		s, lo, hi := args[0].s, args[1].n, args[2].n
		if lo < 0 || hi < lo || hi > int64(len(s)) {
			return nil, fmt.Errorf("comptime string_slice [%d, %d) out of range [0, %d]", lo, hi, len(s))
		}
		return &ctValue{kind: ctString, s: s[lo:hi]}, nil
	case "string_eq":
		return ctBoolOf(args[0].s == args[1].s), nil
	case "char_code":
		return &ctValue{kind: ctInt, n: args[0].n}, nil
	case "char_of_code":
		if c := args[0].n; c < 0 || c > utf8.MaxRune || !utf8.ValidRune(rune(c)) {
			return nil, fmt.Errorf("comptime char_of_code %d is not a Unicode scalar value", c)
		}
		return &ctValue{kind: ctChar, n: args[0].n}, nil
	}
	return nil, fmt.Errorf("comptime cannot call %s", name)
}

// quote renders a compile-time value as source: literals, constructors
// applied to their explicit arguments (the elaborator infers the
// parameters and implicit arguments from the expected type), tuples and
// injections.
func (ev *ctEval) quote(v *ctValue, span ir.Span) (*syntax.Expr, error) {
	lit := func(kind syntax.LitKind, text string) *syntax.Expr {
		return &syntax.Expr{Kind: syntax.ExprLit, Lit: kind, Text: text, Span: span}
	}
	switch v.kind {
	case ctInt:
		return lit(syntax.LitInt, strconv.FormatInt(v.n, 10)), nil
	case ctBool:
		return lit(syntax.LitBool, strconv.FormatBool(v.n != 0)), nil
	case ctChar:
		return lit(syntax.LitChar, string(rune(v.n))), nil
	case ctString:
		return lit(syntax.LitString, v.s), nil
	case ctUnit:
		return lit(syntax.LitInt, "()"), nil
	case ctTuple, ctInl, ctInr:
		var args []*syntax.Expr
		for _, a := range v.args {
			q, err := ev.quote(a, span)
			if err != nil {
				return nil, err
			}
			args = append(args, q)
		}
		switch v.kind {
		case ctInl:
			return &syntax.Expr{Kind: syntax.ExprInl, Value: args[0], Span: span}, nil
		case ctInr:
			return &syntax.Expr{Kind: syntax.ExprInr, Value: args[0], Span: span}, nil
		}
		return &syntax.Expr{Kind: syntax.ExprTuple, Args: args, Span: span}, nil
	case ctCtor:
		head := &syntax.Expr{Kind: syntax.ExprIdent, Name: v.name, Span: span}
		// The parameters and the index variables the constructor
		// abstracts are inferred again from the expected type.
		args := v.args
		if info := ev.e.ctorInfo[v.name]; info != nil && len(info.params)+len(info.locals) <= len(args) {
			args = args[len(info.params)+len(info.locals):]
		}
		var quoted []*syntax.Expr
		for _, a := range args {
			q, err := ev.quote(a, span)
			if err != nil {
				return nil, err
			}
			quoted = append(quoted, q)
		}
		if len(quoted) == 0 {
			return head, nil
		}
		return &syntax.Expr{Kind: syntax.ExprApp, Fn: head, Args: quoted, Span: span}, nil
	}
	return nil, fmt.Errorf("a comptime result is data (literals, constructors, tuples), not a function or type")
}
