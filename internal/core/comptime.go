package core

import (
	"fmt"
	"strconv"
	"strings"
)

// comptimeFuel bounds compile-time evaluation steps; exhausting it is an
// error, so every build terminates and is deterministic.
const comptimeFuel = 1 << 20

// comptimeEval evaluates a closed, effect-free CORE term to an integer or
// boolean in a deterministic sandbox: no effects (perform is rejected),
// no free variables, integer arithmetic with overflow and division
// checks, and calls to declared functions under a step budget. The
// resulting literal replaces the term, so the value is part of the CORE
// module and therefore of the content-addressed build key.
func comptimeEval(t *Term, decls map[string]*Decl) (int64, bool, error) {
	fuel := comptimeFuel
	type val struct {
		n      int64
		isBool bool
	}
	var eval func(t *Term, env map[string]val, depth int) (val, error)
	eval = func(t *Term, env map[string]val, depth int) (val, error) {
		if fuel--; fuel < 0 {
			return val{}, fmt.Errorf("comptime evaluation exceeded %d steps", comptimeFuel)
		}
		if depth > 10000 {
			return val{}, fmt.Errorf("comptime recursion too deep")
		}
		switch t.Kind {
		case KLit:
			switch t.Name {
			case "int", "nat":
				n, err := strconv.ParseInt(t.Text, 0, 64)
				if err != nil {
					n = int64(t.Value)
				}
				return val{n: n}, nil
			case "bool":
				if strings.EqualFold(t.Text, "true") {
					return val{n: 1, isBool: true}, nil
				}
				return val{isBool: true}, nil
			}
			return val{}, fmt.Errorf("comptime cannot evaluate %s literals", t.Name)
		case KVar:
			if v, ok := env[t.Name]; ok {
				return v, nil
			}
			return val{}, fmt.Errorf("comptime code must be closed: %s is not a compile-time value", t.Name)
		case KLet:
			v, err := eval(t.Args[0], env, depth+1)
			if err != nil {
				return v, err
			}
			inner := make(map[string]val, len(env)+1)
			for k, x := range env {
				inner[k] = x
			}
			inner[t.Binds[0].Name] = v
			return eval(t.Args[1], inner, depth+1)
		case KIf:
			c, err := eval(t.Args[0], env, depth+1)
			if err != nil {
				return c, err
			}
			if c.n != 0 {
				return eval(t.Args[1], env, depth+1)
			}
			return eval(t.Args[2], env, depth+1)
		case KPrim:
			if len(t.Args) != 2 {
				break
			}
			a, err := eval(t.Args[0], env, depth+1)
			if err != nil {
				return a, err
			}
			b, err := eval(t.Args[1], env, depth+1)
			if err != nil {
				return b, err
			}
			flag := func(c bool) val {
				if c {
					return val{n: 1, isBool: true}
				}
				return val{isBool: true}
			}
			switch t.Name {
			case "+":
				r := a.n + b.n
				if (r > a.n) != (b.n > 0) {
					return val{}, fmt.Errorf("comptime overflow in %d + %d", a.n, b.n)
				}
				return val{n: r}, nil
			case "-":
				r := a.n - b.n
				if (r < a.n) != (b.n > 0) {
					return val{}, fmt.Errorf("comptime overflow in %d - %d", a.n, b.n)
				}
				return val{n: r}, nil
			case "*":
				if mulOverflows(a.n, b.n) {
					return val{}, fmt.Errorf("comptime overflow in %d * %d", a.n, b.n)
				}
				return val{n: a.n * b.n}, nil
			case "/", "%":
				if b.n == 0 {
					return val{}, fmt.Errorf("comptime division by zero")
				}
				if t.Name == "/" {
					return val{n: a.n / b.n}, nil
				}
				return val{n: a.n % b.n}, nil
			case "=", "==", "≡":
				return flag(a.n == b.n), nil
			case "≠", "!=":
				return flag(a.n != b.n), nil
			case "<":
				return flag(a.n < b.n), nil
			case "≤":
				return flag(a.n <= b.n), nil
			case ">":
				return flag(a.n > b.n), nil
			case "≥":
				return flag(a.n >= b.n), nil
			case "∧", "&&":
				return flag(a.n != 0 && b.n != 0), nil
			case "∨", "||":
				return flag(a.n != 0 || b.n != 0), nil
			}
			return val{}, fmt.Errorf("comptime cannot evaluate operator %s", t.Name)
		case KApp:
			if len(t.Args) == 0 || t.Args[0].Kind != KVar {
				break
			}
			d := decls[t.Args[0].Name]
			if d == nil || d.Body == nil {
				return val{}, fmt.Errorf("comptime call to %s, which has no body in scope", t.Args[0].Name)
			}
			if len(d.Params)+1 != len(t.Args) {
				return val{}, fmt.Errorf("comptime call to %s with %d arguments", d.Name, len(t.Args)-1)
			}
			inner := map[string]val{}
			for i, p := range d.Params {
				v, err := eval(t.Args[i+1], env, depth+1)
				if err != nil {
					return v, err
				}
				inner[p.Name] = v
			}
			return eval(d.Body, inner, depth+1)
		case KPerform:
			return val{}, fmt.Errorf("comptime code is pure: it cannot perform %s", t.Name)
		}
		return val{}, fmt.Errorf("comptime cannot evaluate a %s term", t.Kind)
	}
	v, err := eval(t, map[string]val{}, 0)
	return v.n, v.isBool, err
}
