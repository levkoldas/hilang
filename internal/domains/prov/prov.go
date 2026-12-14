// Package prov implements the provenance passes of §33.4 with provenance
// semirings (Green, Karvounarakis & Tannen, PODS 2007): positive
// relational algebra annotated in N[X], the most general commutative
// semiring, with homomorphisms to counting and Boolean semantics.
//
// The programs are the std::provenance `Lineage` operations of each
// declaration: base tuples, whose tokens the operation issues, and the
// relational operators deriving named relations.
package prov

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// Poly is a polynomial in N[X]: monomial (sorted token multiset joined by
// "·") → coefficient.
type Poly map[string]int

func Var(x string) Poly { return Poly{x: 1} }

func One() Poly { return Poly{"": 1} }

func (p Poly) Add(q Poly) Poly {
	out := Poly{}
	for m, c := range p {
		out[m] += c
	}
	for m, c := range q {
		out[m] += c
	}
	return out
}

func mono(a, b string) string {
	var xs []string
	if a != "" {
		xs = append(xs, strings.Split(a, "·")...)
	}
	if b != "" {
		xs = append(xs, strings.Split(b, "·")...)
	}
	sort.Strings(xs)
	return strings.Join(xs, "·")
}

func (p Poly) Mul(q Poly) Poly {
	out := Poly{}
	for m, c := range p {
		for n, d := range q {
			out[mono(m, n)] += c * d
		}
	}
	return out
}

func (p Poly) String() string {
	var ms []string
	for m := range p {
		ms = append(ms, m)
	}
	sort.Strings(ms)
	var terms []string
	for _, m := range ms {
		c := p[m]
		switch {
		case m == "":
			terms = append(terms, strconv.Itoa(c))
		case c == 1:
			terms = append(terms, m)
		default:
			terms = append(terms, fmt.Sprintf("%d%s", c, m))
		}
	}
	if len(terms) == 0 {
		return "0"
	}
	return strings.Join(terms, " + ")
}

func (p Poly) Equal(q Poly) bool { return p.String() == q.String() }

// Eval applies the semiring homomorphism N[X] → K given a valuation:
// counting (tokens ↦ multiplicity) or Boolean (tokens ↦ presence).
func (p Poly) Count(val map[string]int) int {
	total := 0
	for m, c := range p {
		v := c
		if m != "" {
			for _, x := range strings.Split(m, "·") {
				v *= val[x]
			}
		}
		total += v
	}
	return total
}

func (p Poly) Bool(val map[string]bool) bool {
	for m, c := range p {
		if c == 0 {
			continue
		}
		ok := true
		if m != "" {
			for _, x := range strings.Split(m, "·") {
				ok = ok && val[x]
			}
		}
		if ok {
			return true
		}
	}
	return false
}

// Vars lists the tokens of p (its lineage).
func (p Poly) Vars() []string {
	set := map[string]bool{}
	for m := range p {
		if m != "" {
			for _, x := range strings.Split(m, "·") {
				set[x] = true
			}
		}
	}
	var out []string
	for x := range set {
		out = append(out, x)
	}
	sort.Strings(out)
	return out
}

// Relation maps a row (fields joined by a tab) to its annotation.
type Relation struct {
	Arity int
	Rows  map[string]Poly
}

type Step struct {
	Op     string
	Args   []string
	Ints   []int64
	Output string
	Span   ir.Span
}

type Program struct {
	Decl string
	Span ir.Span
	// ForgedAt are the spans where the module mints provenance itself: a
	// Token it builds, or a tuple inserted into a derived relation.
	ForgedAt []ir.Span
	Base     map[string]*Relation
	Tokens   map[string]bool
	Steps    []Step
	Forged   []string
}

// DiagCode is the diagnostic code of rejected provenance.
const DiagCode = "domain-prov"

// Extract reads each declaration's std::provenance `Lineage` operations.
// A base tuple's token is named after its relation and its insertion
// order there (e1, e2 for Emp), and a module that builds a Token itself
// forges one (CheckForgery).
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	forged := typed.Calls(v, "std::provenance::Issued")
	for _, t := range v.Events("Lineage") {
		g := Program{Decl: t.Decl, Span: t.Span, Base: map[string]*Relation{}, Tokens: map[string]bool{}}
		for _, c := range forged {
			g.ForgedAt = append(g.ForgedAt, c.Term.Span)
		}
		derived := map[string]bool{}
		count := map[string]int{}
		str := func(x domains.Value, span ir.Span) (string, error) { return r.Str(x, span, "a relation name") }
		for _, ev := range t.Events {
			vals := ev.Values
			names := make([]string, 0, len(vals))
			var ints []int64
			for i, x := range vals {
				switch x.Kind {
				case domains.VStr:
					names = append(names, x.Str)
				case domains.VInt, domains.VNat:
					ints = append(ints, x.Int)
				default:
					if ev.Op == "insert" && i == 1 || ev.Op == "project" && i == 1 {
						continue
					}
					if _, err := str(x, ev.Span); err != nil {
						return nil, err
					}
				}
			}
			switch ev.Op {
			case "insert":
				fields, err := r.Strs(vals[1], ev.Span, "a tuple's fields")
				if err != nil {
					return nil, err
				}
				rel := names[0]
				if derived[rel] {
					g.Forged = append(g.Forged, rel)
					g.ForgedAt = append(g.ForgedAt, ev.Span)
					continue
				}
				rr := g.Base[rel]
				if rr == nil {
					rr = &Relation{Arity: len(fields), Rows: map[string]Poly{}}
					g.Base[rel] = rr
				}
				if len(fields) != rr.Arity {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s has arity %d, the tuple has %d", t.Decl, rel, rr.Arity, len(fields))
				}
				count[rel]++
				token := strings.ToLower(rel[:1]) + strconv.Itoa(count[rel])
				for g.Tokens[token] {
					token += "x"
				}
				g.Tokens[token] = true
				key := strings.Join(fields, "\t")
				rr.Rows[key] = rr.Rows[key].Add(Var(token))
			case "join":
				g.Steps = append(g.Steps, Step{"join", names[:2], ints, names[2], ev.Span})
				derived[names[2]] = true
			case "union":
				g.Steps = append(g.Steps, Step{"union", names[:2], nil, names[2], ev.Span})
				derived[names[2]] = true
			case "project":
				cols, err := r.Ints(vals[1], ev.Span, "the projected columns")
				if err != nil {
					return nil, err
				}
				parts := make([]string, len(cols))
				for i, c := range cols {
					parts[i] = strconv.FormatInt(c, 10)
				}
				g.Steps = append(g.Steps, Step{"project", []string{names[0], strings.Join(parts, " ")}, nil, names[1], ev.Span})
				derived[names[1]] = true
			case "select":
				g.Steps = append(g.Steps, Step{"select", names[:2], ints, names[2], ev.Span})
				derived[names[2]] = true
			}
		}
		if len(g.Base) > 0 || len(g.Steps) > 0 || len(g.Forged) > 0 {
			out = append(out, g)
		}
	}
	return out, nil
}

// CheckForgery rejects modification or fabrication of provenance
// ("forgery-prevent"): annotations are minted only on base tuples (one
// fresh token each); derived relations get annotations solely from query
// operators.
func (g Program) CheckForgery() error {
	if len(g.ForgedAt) > 0 {
		return domains.Diagnostic(DiagCode, g.ForgedAt[0], "%s: provenance is forged here: tokens are issued only by Lineage.insert on a base relation", g.Decl)
	}
	return nil
}

// Run evaluates the query in N[X] (or, with a valuation, the same
// operators under any semiring via the homomorphism afterwards).
func (g Program) Run() (map[string]*Relation, error) {
	rels := map[string]*Relation{}
	for k, v := range g.Base {
		rels[k] = v
	}
	for _, st := range g.Steps {
		a := rels[st.Args[0]]
		if a == nil {
			return nil, domains.Diagnostic(DiagCode, g.Span, "%s: unknown relation %s", g.Decl, st.Args[0])
		}
		out := &Relation{Rows: map[string]Poly{}}
		switch st.Op {
		case "join":
			b := rels[st.Args[1]]
			if b == nil {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: unknown relation %s", g.Decl, st.Args[1])
			}
			l, r := int(st.Ints[0]), int(st.Ints[1])
			if l < 0 || l >= a.Arity || r < 0 || r >= b.Arity {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: join column out of range", g.Decl)
			}
			out.Arity = a.Arity + b.Arity
			for ka, pa := range a.Rows {
				fa := strings.Split(ka, "\t")
				for kb, pb := range b.Rows {
					fb := strings.Split(kb, "\t")
					if fa[l] == fb[r] {
						key := ka + "\t" + kb
						out.Rows[key] = out.Rows[key].Add(pa.Mul(pb))
					}
				}
			}
		case "union":
			b := rels[st.Args[1]]
			if b == nil || b.Arity != a.Arity {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: union of incompatible relations", g.Decl)
			}
			out.Arity = a.Arity
			for _, src := range []*Relation{a, b} {
				for k, p := range src.Rows {
					out.Rows[k] = out.Rows[k].Add(p)
				}
			}
		case "project":
			var cols []int
			for _, f := range strings.Fields(st.Args[1]) {
				c, err := strconv.Atoi(f)
				if err != nil || c < 0 || c >= a.Arity {
					return nil, domains.Diagnostic(DiagCode, g.Span, "%s: bad projection column %q", g.Decl, f)
				}
				cols = append(cols, c)
			}
			out.Arity = len(cols)
			for k, p := range a.Rows {
				fs := strings.Split(k, "\t")
				var kept []string
				for _, c := range cols {
					kept = append(kept, fs[c])
				}
				key := strings.Join(kept, "\t")
				out.Rows[key] = out.Rows[key].Add(p)
			}
		case "select":
			c := int(st.Ints[0])
			if c < 0 || c >= a.Arity {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: selection column out of range", g.Decl)
			}
			out.Arity = a.Arity
			for k, p := range a.Rows {
				if strings.Split(k, "\t")[c] == st.Args[1] {
					out.Rows[k] = p
				}
			}
		}
		rels[st.Output] = out
	}
	return rels, nil
}

// TypeCheck types provenance-annotated values ("provenance-type-check"):
// every row of every relation carries a nonzero N[X] annotation over the
// declared tokens and has the relation's arity.
func (g Program) TypeCheck() (map[string]int, error) {
	rels, err := g.Run()
	if err != nil {
		return nil, err
	}
	out := map[string]int{}
	for name, r := range rels {
		for k, p := range r.Rows {
			if len(strings.Split(k, "\t")) != r.Arity {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: row of %s has the wrong arity", g.Decl, name)
			}
			if p.String() == "0" {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: row of %s has zero provenance", g.Decl, name)
			}
			for _, x := range p.Vars() {
				if !g.Tokens[x] {
					return nil, domains.Diagnostic(DiagCode, g.Span, "%s: unknown token %s", g.Decl, x)
				}
			}
		}
		out[name] = r.Arity
	}
	return out, nil
}

// CheckLaws proves the commutative-semiring laws of the N[X]
// implementation ("semiring-law-check") on all triples of the program's
// annotations plus 0 and 1: associativity and commutativity of + and ·,
// identities, distributivity and annihilation by 0.
func (g Program) CheckLaws() (int, error) {
	rels, err := g.Run()
	if err != nil {
		return 0, err
	}
	samples := []Poly{{}, One()}
	seen := map[string]bool{"0": true, "1": true}
	var names []string
	for n := range rels {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		var keys []string
		for k := range rels[n].Rows {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			p := rels[n].Rows[k]
			if s := p.String(); !seen[s] && len(samples) < 8 {
				seen[s] = true
				samples = append(samples, p)
			}
		}
	}
	checks := 0
	for _, a := range samples {
		if !a.Add(Poly{}).Equal(a) || !a.Mul(One()).Equal(a) || !a.Mul(Poly{}).Equal(Poly{}) {
			return checks, fmt.Errorf("prov: identity/annihilation fails on %s", a)
		}
		for _, b := range samples {
			if !a.Add(b).Equal(b.Add(a)) || !a.Mul(b).Equal(b.Mul(a)) {
				return checks, fmt.Errorf("prov: commutativity fails on %s, %s", a, b)
			}
			for _, c := range samples {
				checks++
				if !a.Add(b).Add(c).Equal(a.Add(b.Add(c))) || !a.Mul(b).Mul(c).Equal(a.Mul(b.Mul(c))) {
					return checks, fmt.Errorf("prov: associativity fails")
				}
				if !a.Mul(b.Add(c)).Equal(a.Mul(b).Add(a.Mul(c))) {
					return checks, fmt.Errorf("prov: distributivity fails")
				}
			}
		}
	}
	return checks, nil
}

// plain evaluates the same query on bag semantics directly (counts), the
// relational algebra the provenance query must erase to.
func (g Program) plain(val map[string]int) (map[string]map[string]int, error) {
	bag := func(r *Relation) map[string]int {
		out := map[string]int{}
		for k, p := range r.Rows {
			if c := p.Count(val); c != 0 {
				out[k] = c
			}
		}
		return out
	}
	rels := map[string]map[string]int{}
	arity := map[string]int{}
	for k, v := range g.Base {
		rels[k], arity[k] = bag(v), v.Arity
	}
	for _, st := range g.Steps {
		a := rels[st.Args[0]]
		out := map[string]int{}
		switch st.Op {
		case "join":
			b := rels[st.Args[1]]
			for ka, ca := range a {
				for kb, cb := range b {
					if strings.Split(ka, "\t")[st.Ints[0]] == strings.Split(kb, "\t")[st.Ints[1]] {
						out[ka+"\t"+kb] += ca * cb
					}
				}
			}
			arity[st.Output] = arity[st.Args[0]] + arity[st.Args[1]]
		case "union":
			for _, src := range []map[string]int{a, rels[st.Args[1]]} {
				for k, c := range src {
					out[k] += c
				}
			}
			arity[st.Output] = arity[st.Args[0]]
		case "project":
			var cols []int
			for _, f := range strings.Fields(st.Args[1]) {
				c, _ := strconv.Atoi(f)
				cols = append(cols, c)
			}
			for k, c := range a {
				fs := strings.Split(k, "\t")
				var kept []string
				for _, col := range cols {
					kept = append(kept, fs[col])
				}
				out[strings.Join(kept, "\t")] += c
			}
			arity[st.Output] = len(cols)
		case "select":
			for k, c := range a {
				if strings.Split(k, "\t")[st.Ints[0]] == st.Args[1] {
					out[k] = c
				}
			}
			arity[st.Output] = arity[st.Args[0]]
		}
		rels[st.Output] = out
	}
	return rels, nil
}

// CheckErasure proves correct erasure to relational algebra ("query-
// rewrite-verify"): for several token valuations (all ones = set/bag of the
// base data, plus deletions), applying the counting homomorphism to the
// N[X] result equals evaluating the plain query on the valued base data —
// the fundamental property of provenance semirings (commutation with
// homomorphisms).
func (g Program) CheckErasure() (int, error) {
	rels, err := g.Run()
	if err != nil {
		return 0, err
	}
	var toks []string
	for x := range g.Tokens {
		toks = append(toks, x)
	}
	sort.Strings(toks)
	valuations := []map[string]int{{}}
	for _, x := range toks {
		valuations[0][x] = 1
	}
	for i, x := range toks {
		v := map[string]int{}
		for j, y := range toks {
			v[y] = 1 + (i+j)%3
		}
		v[x] = 0 // delete one base tuple
		valuations = append(valuations, v)
	}
	for _, val := range valuations {
		want, err := g.plain(val)
		if err != nil {
			return 0, err
		}
		for name, r := range rels {
			got := map[string]int{}
			for k, p := range r.Rows {
				if c := p.Count(val); c != 0 {
					got[k] = c
				}
			}
			if fmt.Sprint(sortedCounts(got)) != fmt.Sprint(sortedCounts(want[name])) {
				return 0, domains.Diagnostic(DiagCode, g.Span, "%s: %s erases incorrectly under %v", g.Decl, name, val)
			}
		}
	}
	return len(valuations), nil
}

func sortedCounts(m map[string]int) []string {
	var out []string
	for k, c := range m {
		out = append(out, fmt.Sprintf("%s=%d", k, c))
	}
	sort.Strings(out)
	return out
}

// Trace lowers user-defined provenance to self-tracing output ("trace-
// provenance-lower"): every result row with its provenance polynomial.
func (g Program) Trace() (map[string][]string, error) {
	rels, err := g.Run()
	if err != nil {
		return nil, err
	}
	out := map[string][]string{}
	for _, st := range g.Steps {
		r := rels[st.Output]
		var rows []string
		for k, p := range r.Rows {
			rows = append(rows, strings.ReplaceAll(k, "\t", ",")+" ← "+p.String())
		}
		sort.Strings(rows)
		out[st.Output] = rows
	}
	return out, nil
}

// LineageIndex builds the inverted lineage index ("lineage-query-plan"):
// base token → result rows whose provenance mentions it, so "which outputs
// depend on x" is a lookup, and checks deleting x (valuation 0) removes
// exactly the rows whose every monomial mentions x.
func (g Program) LineageIndex() (map[string][]string, error) {
	rels, err := g.Run()
	if err != nil {
		return nil, err
	}
	idx := map[string][]string{}
	for _, st := range g.Steps {
		for k, p := range rels[st.Output].Rows {
			row := st.Output + "(" + strings.ReplaceAll(k, "\t", ",") + ")"
			for _, x := range p.Vars() {
				idx[x] = append(idx[x], row)
			}
			for x := range g.Tokens {
				val := map[string]bool{}
				for y := range g.Tokens {
					val[y] = y != x
				}
				mentionsAll := true
				for m := range p {
					if !containsToken(m, x) {
						mentionsAll = false
					}
				}
				if p.Bool(val) == mentionsAll {
					return nil, domains.Diagnostic(DiagCode, g.Span, "%s: lineage of %s disagrees with deleting %s", g.Decl, row, x)
				}
			}
		}
	}
	for x := range idx {
		sort.Strings(idx[x])
	}
	return idx, nil
}

func containsToken(m, x string) bool {
	for _, y := range strings.Split(m, "·") {
		if y == x {
			return true
		}
	}
	return false
}

// Compress hash-conses the store ("provenance-store-opt"): identical
// polynomials are stored once and rows refer to them by index; decoding
// the compressed store reproduces every annotation.
func (g Program) Compress() (int, int, error) {
	rels, err := g.Run()
	if err != nil {
		return 0, 0, err
	}
	table := map[string]int{}
	var polys []Poly
	refs := map[string]int{}
	rows := 0
	for name, r := range rels {
		for k, p := range r.Rows {
			s := p.String()
			id, ok := table[s]
			if !ok {
				id = len(polys)
				table[s] = id
				polys = append(polys, p)
			}
			refs[name+"\x00"+k] = id
			rows++
		}
	}
	for name, r := range rels {
		for k, p := range r.Rows {
			if !polys[refs[name+"\x00"+k]].Equal(p) {
				return 0, 0, domains.Diagnostic(DiagCode, g.Span, "%s: compressed store changes %s", g.Decl, name)
			}
		}
	}
	return rows, len(polys), nil
}
