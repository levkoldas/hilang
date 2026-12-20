package protocol

import (
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strings"

	"hilang/internal/domains"
)

// ProVerif renders the compiled roles in the applied pi calculus of
// ProVerif ("tamarin-proverif-bridge"): one process per role variant over
// the public channel c, each generating its fresh names with new, opening
// what it receives with the destructors (fst, snd, dec, adec) and checking
// what it can rebuild with if; authentication events with an injective
// agreement query per event; a secrecy query per claim, by publishing a
// private witness encrypted under the role's value of the secret. Long-term
// keys are private free names; Diffie–Hellman generators are constants
// with the exponentiation equation.
func (pr Protocol) ProVerif() (string, error) {
	scripts, err := pr.Compile()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString("free c: channel.\n" +
		"fun enc(bitstring, bitstring): bitstring.\nreduc forall k: bitstring, m: bitstring; dec(k, enc(k, m)) = m.\n" +
		"fun pk(bitstring): bitstring.\nfun aenc(bitstring, bitstring): bitstring.\n" +
		"reduc forall k: bitstring, m: bitstring; adec(k, aenc(pk(k), m)) = m.\n" +
		"fun h(bitstring): bitstring.\nfun pair(bitstring, bitstring): bitstring.\n" +
		"reduc forall x: bitstring, y: bitstring; fst(pair(x, y)) = x.\nreduc forall x: bitstring, y: bitstring; snd(pair(x, y)) = y.\n" +
		"fun exp(bitstring, bitstring): bitstring.\n")
	names, bases := map[string]bool{}, map[string]bool{}
	var collect func(t *Term)
	collect = func(t *Term) {
		if t.Fn == "" && !isVar(t) {
			names[t.Name] = true
		}
		if t.Fn == "exp" && t.Args[0].Fn == "" && !isVar(t.Args[0]) {
			bases[t.Args[0].Name] = true
		}
		for _, a := range t.Args {
			collect(a)
		}
	}
	events := map[string]bool{}
	for _, sc := range scripts {
		for _, st := range sc.Steps {
			collect(st.T)
			if st.Event != "" {
				events[st.Event] = true
			}
		}
		for _, c := range sc.Claims {
			collect(c.T)
		}
	}
	for _, t := range pr.Known {
		collect(t)
	}
	for _, n := range slices.Sorted(maps.Keys(names)) {
		switch {
		case bases[n]:
			fmt.Fprintf(&b, "const %s: bitstring.\nequation forall x: bitstring, y: bitstring; exp(exp(%s, x), y) = exp(exp(%s, y), x).\n", pvName(n), pvName(n), pvName(n))
		case pr.LongTerm[n]:
			fmt.Fprintf(&b, "free %s: bitstring [private].\n", pvName(n))
		case pr.Fresh[n]:
		default:
			fmt.Fprintf(&b, "free %s: bitstring.\n", pvName(n))
		}
	}
	for _, e := range slices.Sorted(maps.Keys(events)) {
		fmt.Fprintf(&b, "event begin_%s(bitstring).\nevent end_%s(bitstring).\n", pvName(e), pvName(e))
		fmt.Fprintf(&b, "query x: bitstring; inj-event(end_%s(x)) ==> inj-event(begin_%s(x)).\n", pvName(e), pvName(e))
	}
	var procs []string
	for i, sc := range scripts {
		for j := range sc.Claims {
			w := fmt.Sprintf("secret_%d_%d", i, j)
			fmt.Fprintf(&b, "free %s: bitstring [private].\nquery attacker(%s).\n", w, w)
		}
	}
	for i, sc := range scripts {
		name := fmt.Sprintf("%s_%d", pvName(sc.Role), i)
		procs = append(procs, "!"+name)
		fmt.Fprintf(&b, "let %s =\n", name)
		for _, n := range sc.Generated {
			fmt.Fprintf(&b, "  new %s: bitstring;\n", pvName(n))
		}
		bound := map[string]bool{}
		for k, st := range sc.Steps {
			switch st.Op {
			case "send":
				fmt.Fprintf(&b, "  out(c, %s);\n", pvTerm(st.T))
			case "begin", "end":
				fmt.Fprintf(&b, "  event %s_%s(%s);\n", st.Op, pvName(st.Event), pvTerm(st.T))
			case "recv":
				m := fmt.Sprintf("m%d", k)
				fmt.Fprintf(&b, "  in(c, %s: bitstring);\n", m)
				open(&b, m, st.T, bound)
			}
		}
		for j, c := range sc.Claims {
			fmt.Fprintf(&b, "  out(c, enc(%s, secret_%d_%d));\n", pvTerm(c.T), i, j)
		}
		b.WriteString("  0.\n")
	}
	b.WriteString("process\n" + strings.Join(procs, " | ") + "\n")
	return b.String(), nil
}

// open decomposes the received message expr along the pattern p: a
// pattern whose variables are all bound is checked for equality, the first
// occurrence of a variable binds it, and pairs and ciphertexts holding
// unbound variables are opened (the compiler leaves variables nowhere
// else).
func open(b *strings.Builder, expr string, p *Term, bound map[string]bool) {
	switch {
	case allBound(p, bound):
		fmt.Fprintf(b, "  if %s = %s then\n", expr, pvTerm(p))
	case isVar(p):
		bound[p.Name] = true
		fmt.Fprintf(b, "  let %s = %s in\n", pvName(p.Name), expr)
	case p.Fn == "pair":
		open(b, "fst("+expr+")", p.Args[0], bound)
		open(b, "snd("+expr+")", p.Args[1], bound)
	case p.Fn == "enc":
		open(b, "dec("+pvTerm(p.Args[0])+", "+expr+")", p.Args[1], bound)
	default: // aenc(pk(k), m): the compiler opens nothing else
		open(b, "adec("+pvTerm(p.Args[0].Args[0])+", "+expr+")", p.Args[1], bound)
	}
}

// allBound reports whether every variable of p is bound.
func allBound(p *Term, bound map[string]bool) bool {
	if isVar(p) {
		return bound[p.Name]
	}
	for _, a := range p.Args {
		if !allBound(a, bound) {
			return false
		}
	}
	return true
}

// pvName maps a HILANG name to a ProVerif identifier.
func pvName(n string) string {
	var b strings.Builder
	for _, r := range n {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_':
			b.WriteRune(r)
		case r == '?':
			b.WriteString("v_")
		default:
			fmt.Fprintf(&b, "_%x_", r)
		}
	}
	s := b.String()
	if s == "" || s[0] >= '0' && s[0] <= '9' {
		s = "n_" + s
	}
	return s
}

// pvTerm writes a term, a flattened exponent as nested exp.
func pvTerm(t *Term) string {
	if t.Fn == "" {
		return pvName(t.Name)
	}
	if t.Fn == "exp" && len(t.Args) > 2 {
		inner := &Term{Fn: "exp", Args: t.Args[:len(t.Args)-1]}
		return "exp(" + pvTerm(inner) + ", " + pvTerm(t.Args[len(t.Args)-1]) + ")"
	}
	parts := make([]string, len(t.Args))
	for i, a := range t.Args {
		parts[i] = pvTerm(a)
	}
	return t.Fn + "(" + strings.Join(parts, ", ") + ")"
}

// CheckProVerif validates a model ProVerif renders against the grammar
// subset it uses: every declaration and process line has its shape, every
// name a term uses is declared, generated by new or bound by an earlier in
// or let, functions and destructors are applied to their arity, events are
// declared before use, and every role the process replicates is defined.
func CheckProVerif(src string) error {
	arity := map[string]int{}
	names := map[string]bool{"c": true}
	events := map[string]bool{}
	roles := map[string]bool{}
	var bound map[string]bool
	var term func(s string) error
	term = func(s string) error {
		s = strings.TrimSpace(s)
		open := strings.IndexByte(s, '(')
		if open < 0 {
			if !names[s] && !bound[s] {
				return fmt.Errorf("proverif: undeclared name %q", s)
			}
			return nil
		}
		fn := s[:open]
		if !strings.HasSuffix(s, ")") {
			return fmt.Errorf("proverif: malformed term %q", s)
		}
		args := splitArgs(s[open+1 : len(s)-1])
		if n, ok := arity[fn]; !ok || n != len(args) {
			return fmt.Errorf("proverif: %s/%d is not a declared function", fn, len(args))
		}
		for _, a := range args {
			if err := term(a); err != nil {
				return err
			}
		}
		return nil
	}
	reducRE := regexp.MustCompile(`^reduc forall [^;]+; (\w+)\(`)
	lines := strings.Split(strings.TrimSpace(src), "\n")
	for i := 0; i < len(lines); i++ {
		line := strings.TrimSpace(lines[i])
		switch {
		case strings.HasPrefix(line, "fun "):
			sig := strings.TrimPrefix(line, "fun ")
			open, closing := strings.IndexByte(sig, '('), strings.IndexByte(sig, ')')
			if open < 0 || closing < open {
				return fmt.Errorf("proverif: malformed %q", line)
			}
			arity[sig[:open]] = len(splitArgs(sig[open+1 : closing]))
		case strings.HasPrefix(line, "reduc "):
			m := reducRE.FindStringSubmatch(line)
			if m == nil || !strings.HasSuffix(line, ".") || !strings.Contains(line, "=") {
				return fmt.Errorf("proverif: malformed %q", line)
			}
			lhs := line[strings.Index(line, m[1]+"("):strings.LastIndex(line, "=")]
			arity[m[1]] = len(splitArgs(strings.TrimSpace(lhs)[len(m[1])+1 : len(strings.TrimSpace(lhs))-1]))
		case strings.HasPrefix(line, "equation "):
			if !strings.HasSuffix(line, ".") || !strings.Contains(line, "=") {
				return fmt.Errorf("proverif: malformed %q", line)
			}
		case strings.HasPrefix(line, "free "), strings.HasPrefix(line, "const "):
			name, _, ok := strings.Cut(strings.Fields(line)[1], ":")
			if !ok {
				return fmt.Errorf("proverif: malformed %q", line)
			}
			names[name] = true
		case strings.HasPrefix(line, "event "):
			name, _, _ := strings.Cut(strings.TrimPrefix(line, "event "), "(")
			events[name] = true
		case strings.HasPrefix(line, "query attacker("):
			if err := term(strings.TrimSuffix(strings.TrimPrefix(line, "query attacker("), ").")); err != nil {
				return err
			}
		case strings.HasPrefix(line, "query x: bitstring; inj-event("):
			for _, part := range strings.Split(strings.TrimSuffix(line, "."), "inj-event(")[1:] {
				name, _, _ := strings.Cut(part, "(")
				if !events[name] {
					return fmt.Errorf("proverif: query on undeclared event %s", name)
				}
			}
		case strings.HasPrefix(line, "let ") && strings.HasSuffix(line, " ="):
			roles[strings.TrimSuffix(strings.TrimPrefix(line, "let "), " =")] = true
			bound = map[string]bool{}
			for i++; i < len(lines) && strings.TrimSpace(lines[i]) != "0."; i++ {
				step := strings.TrimSpace(lines[i])
				switch {
				case strings.HasPrefix(step, "new ") && strings.HasSuffix(step, ": bitstring;"):
					bound[strings.TrimSuffix(strings.TrimPrefix(step, "new "), ": bitstring;")] = true
				case strings.HasPrefix(step, "out(c, ") && strings.HasSuffix(step, ");"):
					if err := term(strings.TrimSuffix(strings.TrimPrefix(step, "out(c, "), ");")); err != nil {
						return err
					}
				case strings.HasPrefix(step, "in(c, ") && strings.HasSuffix(step, ": bitstring);"):
					bound[strings.TrimSuffix(strings.TrimPrefix(step, "in(c, "), ": bitstring);")] = true
				case strings.HasPrefix(step, "let ") && strings.HasSuffix(step, " in"):
					v, e, ok := strings.Cut(strings.TrimSuffix(strings.TrimPrefix(step, "let "), " in"), " = ")
					if !ok {
						return fmt.Errorf("proverif: malformed %q", step)
					}
					if err := term(e); err != nil {
						return err
					}
					bound[v] = true
				case strings.HasPrefix(step, "if ") && strings.HasSuffix(step, " then"):
					l, r, ok := strings.Cut(strings.TrimSuffix(strings.TrimPrefix(step, "if "), " then"), " = ")
					if !ok {
						return fmt.Errorf("proverif: malformed %q", step)
					}
					if err := term(l); err != nil {
						return err
					}
					if err := term(r); err != nil {
						return err
					}
				case strings.HasPrefix(step, "event ") && strings.HasSuffix(step, ");"):
					name, arg, _ := strings.Cut(strings.TrimSuffix(strings.TrimPrefix(step, "event "), ";"), "(")
					if !events[name] {
						return fmt.Errorf("proverif: undeclared event %s", name)
					}
					if err := term(strings.TrimSuffix(arg, ")")); err != nil {
						return err
					}
				default:
					return fmt.Errorf("proverif: malformed process step %q", step)
				}
			}
			if i == len(lines) {
				return fmt.Errorf("proverif: unterminated process")
			}
			bound = nil
		case line == "process":
			if i+1 >= len(lines) {
				return fmt.Errorf("proverif: no main process")
			}
			for _, r := range strings.Split(lines[i+1], "|") {
				if !roles[strings.TrimPrefix(strings.TrimSpace(r), "!")] {
					return fmt.Errorf("proverif: the process runs undefined role %q", r)
				}
			}
			i++
		default:
			return fmt.Errorf("proverif: unexpected line %q", line)
		}
	}
	return nil
}

// splitArgs splits a comma-separated argument list at depth 0.
func splitArgs(s string) []string {
	var out []string
	depth, start := 0, 0
	for i, c := range s {
		switch c {
		case '(':
			depth++
		case ')':
			depth--
		case ',':
			if depth == 0 {
				out = append(out, s[start:i])
				start = i + 1
			}
		}
	}
	if strings.TrimSpace(s) != "" {
		out = append(out, s[start:])
	}
	return out
}

var resultRE = regexp.MustCompile(`(?m)^RESULT (.*) is (true|false|cannot be proved)\.$`)

// RunProVerif runs ProVerif on the model when it is installed and checks
// its verdicts against the bounded-session analysis, which found no attack:
// a query ProVerif refutes is an error (the bounded search missed an attack
// with more sessions), one it cannot prove is recorded (ProVerif
// over-approximates), and without ProVerif the outcome is Skipped.
func RunProVerif(decl, model string) (domains.External, error) {
	ext, out, err := domains.RunExternal("proverif", "model.pv", []byte(model))
	if err != nil || ext.Status == domains.Skipped {
		return ext, err
	}
	results := resultRE.FindAllStringSubmatch(string(out), -1)
	if len(results) == 0 {
		return domains.External{}, fmt.Errorf("%s: ProVerif reported no results:\n%s", decl, out)
	}
	var unproved []string
	for _, r := range results {
		switch r[2] {
		case "false":
			return domains.External{}, fmt.Errorf("%s: ProVerif finds an attack on %s with unbounded sessions", decl, r[1])
		case "cannot be proved":
			unproved = append(unproved, r[1])
		}
	}
	if len(unproved) > 0 {
		ext.Detail = "cannot be proved: " + strings.Join(unproved, "; ")
	}
	return ext, nil
}
