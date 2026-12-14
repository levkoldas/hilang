// Package solver runs external SMT solvers (Z3, cvc5) over SMT-LIB2 as
// independent confirmations of the kernel's proof obligations
// (choices.md C4). The in-process certificates replayed by the kernel are
// the admission path; a solver answer is never trusted as a proof. A
// solver that finds an obligation satisfiable (a counterexample) or
// disagrees with another solver is reported as a hard error by the caller.
package solver

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"hilang/internal/bv"
)

// DefaultTimeout is the deterministic per-obligation solver timeout (§11).
const DefaultTimeout = 5 * time.Second

// Result is one external solver check.
type Result struct {
	Solver string `json:"solver"`
	Status string `json:"status"` // sat, unsat or unknown
	Raw    string `json:"raw"`
}

// Available returns the name of the first installed solver in preference order.
func Available(names ...string) string {
	for _, name := range names {
		if _, err := exec.LookPath(name); err == nil {
			return name
		}
	}
	return ""
}

func argsFor(name string) []string {
	switch name {
	case "cvc5":
		return []string{"--lang=smt2", "--produce-models", "-"}
	default:
		return []string{"-smt2", "-in"}
	}
}

// Check runs a solver on an SMT-LIB2 script and reads its first answer.
func Check(name, script string) (Result, error) {
	raw, err := run(name, script)
	if err != nil {
		return Result{}, err
	}
	status := "unknown"
	for _, line := range strings.Split(raw, "\n") {
		switch strings.TrimSpace(line) {
		case "unsat":
			status = "unsat"
		case "sat":
			status = "sat"
		case "unknown":
		default:
			continue
		}
		break
	}
	return Result{Solver: name, Status: status, Raw: raw}, nil
}

// Model asks a solver for a model of a satisfiable script.
func Model(name, script string) (string, error) {
	raw, err := run(name, strings.TrimSuffix(script, "(check-sat)\n")+"(check-sat)\n(get-model)\n")
	if err != nil {
		return "", err
	}
	raw = strings.TrimSpace(raw)
	raw, _ = strings.CutPrefix(raw, "sat")
	return strings.TrimSpace(raw), nil
}

func run(name, script string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), DefaultTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, argsFor(name)...)
	cmd.Stdin = strings.NewReader(script)
	var out, errOut bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &errOut
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("%s: %w: %s", name, err, strings.TrimSpace(errOut.String()))
	}
	return out.String(), nil
}

// Script is the SMT-LIB2 query hyps ∧ ¬goal for a kernel obligation, whose
// goal and hypotheses are formulas of the refinement logic: integer
// polynomials over variables and uninterpreted applications, compared and
// combined with ∧ ∨ ¬ ⇒. The query is unsatisfiable exactly when the
// obligation is valid.
func Script(goal string, hyps []string) (string, error) {
	t := &translator{funcs: map[string]int{}, consts: map[string]bool{}}
	asserts := make([]string, 0, len(hyps)+1)
	for _, h := range hyps {
		s, err := t.formula(h)
		if err != nil {
			return "", fmt.Errorf("hypothesis %q: %w", h, err)
		}
		asserts = append(asserts, s)
	}
	g, err := t.formula(goal)
	if err != nil {
		return "", fmt.Errorf("goal %q: %w", goal, err)
	}
	asserts = append(asserts, "(not "+g+")")
	var b strings.Builder
	b.WriteString("(set-option :produce-models true)\n(set-logic ALL)\n")
	consts := make([]string, 0, len(t.consts))
	for c := range t.consts {
		consts = append(consts, c)
	}
	sort.Strings(consts)
	for _, c := range consts {
		fmt.Fprintf(&b, "(declare-fun %s () Int)\n", c)
	}
	funcs := make([]string, 0, len(t.funcs))
	for f := range t.funcs {
		funcs = append(funcs, f)
	}
	sort.Strings(funcs)
	for _, f := range funcs {
		fmt.Fprintf(&b, "(declare-fun %s (%s) Int)\n", f, strings.TrimSpace(strings.Repeat("Int ", t.funcs[f])))
	}
	for _, a := range asserts {
		fmt.Fprintf(&b, "(assert %s)\n", a)
	}
	b.WriteString("(check-sat)\n")
	return b.String(), nil
}

// --- Translation of the formula text. ---

type token struct {
	kind byte // i identifier, n number, o operator, ( )
	text string
}

var operators = []string{"⇒", "=>", "∨", "||", "∧", "&&", "¬", "≡", "≤", "≥", "≠", "<=", ">=", "==", "!=", "<", ">", "=", "+", "-", "*", ",", "!"}

func tokenize(src string) ([]token, error) {
	var out []token
	for i := 0; i < len(src); {
		r, n := utf8.DecodeRuneInString(src[i:])
		switch {
		case unicode.IsSpace(r):
			i += n
		case r == '(' || r == ')':
			out = append(out, token{kind: byte(r), text: string(r)})
			i++
		case unicode.IsDigit(r):
			j := i
			for j < len(src) && src[j] >= '0' && src[j] <= '9' {
				j++
			}
			out = append(out, token{kind: 'n', text: src[i:j]})
			i = j
		case unicode.IsLetter(r) || r == '_' || r == '$':
			j := i
			for j < len(src) {
				r, n := utf8.DecodeRuneInString(src[j:])
				if !unicode.IsLetter(r) && !unicode.IsDigit(r) && !strings.ContainsRune("_'$?!.", r) {
					break
				}
				j += n
			}
			out = append(out, token{kind: 'i', text: src[i:j]})
			i = j
		default:
			found := false
			for _, op := range operators {
				if strings.HasPrefix(src[i:], op) {
					out = append(out, token{kind: 'o', text: op})
					i += len(op)
					found = true
					break
				}
			}
			if !found {
				return nil, fmt.Errorf("unexpected %q", r)
			}
		}
	}
	return out, nil
}

type translator struct {
	toks   []token
	pos    int
	funcs  map[string]int
	consts map[string]bool
}

func (t *translator) formula(src string) (string, error) {
	toks, err := tokenize(src)
	if err != nil {
		return "", err
	}
	t.toks, t.pos = toks, 0
	out, err := t.implies()
	if err != nil {
		return "", err
	}
	if t.pos != len(t.toks) {
		return "", fmt.Errorf("trailing %q", t.toks[t.pos].text)
	}
	return out, nil
}

func (t *translator) peek() token {
	if t.pos < len(t.toks) {
		return t.toks[t.pos]
	}
	return token{}
}

func (t *translator) at(texts ...string) bool {
	p := t.peek()
	for _, s := range texts {
		if p.kind == 'o' && p.text == s {
			return true
		}
	}
	return false
}

func (t *translator) implies() (string, error) {
	l, err := t.or()
	if err != nil {
		return "", err
	}
	if t.at("⇒", "=>") {
		t.pos++
		r, err := t.implies()
		if err != nil {
			return "", err
		}
		return "(=> " + l + " " + r + ")", nil
	}
	return l, nil
}

func (t *translator) or() (string, error) {
	return t.chain("or", []string{"∨", "||"}, t.and)
}

func (t *translator) and() (string, error) {
	return t.chain("and", []string{"∧", "&&"}, t.unary)
}

func (t *translator) chain(op string, texts []string, next func() (string, error)) (string, error) {
	first, err := next()
	if err != nil {
		return "", err
	}
	parts := []string{first}
	for t.at(texts...) {
		t.pos++
		p, err := next()
		if err != nil {
			return "", err
		}
		parts = append(parts, p)
	}
	if len(parts) == 1 {
		return first, nil
	}
	return "(" + op + " " + strings.Join(parts, " ") + ")", nil
}

func (t *translator) unary() (string, error) {
	if t.at("¬", "!") {
		t.pos++
		f, err := t.unary()
		if err != nil {
			return "", err
		}
		return "(not " + f + ")", nil
	}
	if p := t.peek(); p.kind == 'i' && (p.text == "true" || p.text == "false") {
		t.pos++
		return p.text, nil
	}
	if t.peek().kind == '(' {
		// A parenthesized formula, unless arithmetic or a comparison
		// follows it: then it is a parenthesized term.
		save := t.pos
		t.pos++
		if f, err := t.implies(); err == nil && t.peek().kind == ')' {
			t.pos++
			if !t.at("+", "-", "*", "=", "==", "≡", "≠", "!=", "<", ">", "≤", "≥", "<=", ">=") {
				return f, nil
			}
		}
		t.pos = save
	}
	return t.comparison()
}

func (t *translator) comparison() (string, error) {
	l, err := t.sum()
	if err != nil {
		return "", err
	}
	p := t.peek()
	if p.kind != 'o' {
		return "", fmt.Errorf("expected a comparison after %s", l)
	}
	t.pos++
	r, err := t.sum()
	if err != nil {
		return "", err
	}
	switch p.text {
	case "=", "==", "≡":
		return "(= " + l + " " + r + ")", nil
	case "≠", "!=":
		return "(not (= " + l + " " + r + "))", nil
	case "<":
		return "(< " + l + " " + r + ")", nil
	case ">":
		return "(> " + l + " " + r + ")", nil
	case "≤", "<=":
		return "(<= " + l + " " + r + ")", nil
	case "≥", ">=":
		return "(>= " + l + " " + r + ")", nil
	}
	return "", fmt.Errorf("unsupported comparison %q", p.text)
}

func (t *translator) sum() (string, error) {
	first, err := t.product()
	if err != nil {
		return "", err
	}
	out := first
	for t.at("+", "-") {
		op := t.toks[t.pos].text
		t.pos++
		next, err := t.product()
		if err != nil {
			return "", err
		}
		out = "(" + op + " " + out + " " + next + ")"
	}
	return out, nil
}

func (t *translator) product() (string, error) {
	first, err := t.factor()
	if err != nil {
		return "", err
	}
	out := first
	for t.at("*") {
		t.pos++
		next, err := t.factor()
		if err != nil {
			return "", err
		}
		out = "(* " + out + " " + next + ")"
	}
	return out, nil
}

func (t *translator) factor() (string, error) {
	p := t.peek()
	switch {
	case p.kind == 'o' && p.text == "-":
		t.pos++
		f, err := t.factor()
		if err != nil {
			return "", err
		}
		return "(- " + f + ")", nil
	case p.kind == 'n':
		t.pos++
		if _, err := strconv.ParseUint(p.text, 10, 64); err != nil {
			return "", fmt.Errorf("integer literal %s: %w", p.text, err)
		}
		return p.text, nil
	case p.kind == '(':
		t.pos++
		s, err := t.sum()
		if err != nil {
			return "", err
		}
		if t.peek().kind != ')' {
			return "", errors.New("missing )")
		}
		t.pos++
		return s, nil
	case p.kind == 'i':
		t.pos++
		name := symbol(p.text)
		if t.peek().kind != '(' {
			t.consts[name] = true
			return name, nil
		}
		t.pos++
		var args []string
		for t.peek().kind != ')' {
			a, err := t.sum()
			if err != nil {
				return "", err
			}
			args = append(args, a)
			if t.at(",") {
				t.pos++
			} else if t.peek().kind != ')' {
				return "", errors.New("malformed application")
			}
		}
		t.pos++
		if len(args) == 0 {
			t.consts[name] = true
			return name, nil
		}
		if n, ok := t.funcs[name]; ok && n != len(args) {
			return "", fmt.Errorf("%s is applied to %d and %d arguments", p.text, n, len(args))
		}
		t.funcs[name] = len(args)
		return "(" + name + " " + strings.Join(args, " ") + ")", nil
	}
	return "", fmt.Errorf("unexpected %q", p.text)
}

// symbol renders an identifier as an SMT-LIB symbol: a simple symbol
// when it is one and no reserved word, else a quoted |symbol|.
func symbol(name string) string {
	simple := name != ""
	for _, r := range name {
		if !(r < utf8.RuneSelf && (unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_')) {
			simple = false
		}
	}
	if simple && !reserved[name] && !unicode.IsDigit(rune(name[0])) {
		return name
	}
	return "|" + strings.ReplaceAll(strings.ReplaceAll(name, "|", "_"), `\`, "_") + "|"
}

var reserved = map[string]bool{
	"and": true, "or": true, "not": true, "ite": true, "let": true, "forall": true, "exists": true,
	"Int": true, "Bool": true, "true": true, "false": true, "assert": true, "distinct": true,
	"div": true, "mod": true, "abs": true, "par": true, "as": true, "_": true,
}

// ProveBitVector proves equivalence of two 64-bit expressions for all inputs.
func ProveBitVector(a, b *bv.Expr, limit int) bool {
	return bv.ProveEqual(a, b, limit)
}
