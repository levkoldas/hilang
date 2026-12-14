// Package laws is the class law checker of the data-type domains (§30.4,
// §33.4, §34.3): a class whose instances must obey laws (a codec's round
// trip, a measure's monoid laws, a provenance semiring's laws) names each
// law as a statement about an instance, and every instance the module has
// must come with a kernel-proved theorem of that statement. The theorem's
// goal is the kernel's canonical rendering of the statement, so the check
// compares the proved goal, not a name or a comment.
package laws

import (
	"fmt"
	"regexp"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// Law is one law of a class: Statement is the goal of its theorem with I
// for the instance and $1, $2, … for the theorem's variables (any names,
// each standing for the same variable wherever it occurs).
type Law struct {
	Name      string
	Statement string
}

// Instance is an instance of a class and the theorems proving its laws.
type Instance struct {
	Decl   *core.Decl
	Proved map[string]string // law → theorem
}

// Instances returns the instances of class in the module: the instance
// declarations whose type is `class T`. class is the class's qualified
// name (std::codec::Codec).
func Instances(v *domains.View, class string) []*core.Decl {
	var out []*core.Decl
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || len(d.Params) != 0 || d.Result == nil || d.Result.Kind != core.KCon {
			continue
		}
		if d.Result.Name == class {
			out = append(out, d)
		}
	}
	return out
}

func unqualified(name string) string {
	if i := strings.LastIndex(name, "::"); i >= 0 {
		return name[i+2:]
	}
	return name
}

// Check finds, for every instance of class, a proved theorem of every law.
// An instance missing one is a diagnostic at the instance, under code.
func Check(v *domains.View, class string, laws []Law, code string) ([]Instance, error) {
	var out []Instance
	for _, inst := range Instances(v, class) {
		got := Instance{Decl: inst, Proved: map[string]string{}}
		for _, l := range laws {
			match := statement(l.Statement, inst.Name)
			for i := range v.Data.Decls {
				d := &v.Data.Decls[i]
				if d.Kind == "theorem" && d.Proof != nil && match(d.Proof.Goal) {
					got.Proved[l.Name] = d.Name
					break
				}
			}
			if got.Proved[l.Name] == "" {
				return nil, domains.Diagnostic(code, inst.Span, "instance %s of %s has no proved %s law: a theorem `%s` is required",
					inst.Name, unqualified(class), l.Name, strings.ReplaceAll(l.Statement, "I", inst.Name))
			}
		}
		out = append(out, got)
	}
	return out, nil
}

var variable = regexp.MustCompile(`\$[0-9]+|\bI\b`)

// statement compiles a law statement for an instance into a matcher of
// goals: the same text with $n standing for one variable throughout.
func statement(s, inst string) func(goal string) bool {
	var b strings.Builder
	b.WriteString("^")
	var vars []string
	last := 0
	for _, loc := range variable.FindAllStringIndex(s, -1) {
		b.WriteString(regexp.QuoteMeta(s[last:loc[0]]))
		tok := s[loc[0]:loc[1]]
		if tok == "I" {
			b.WriteString(regexp.QuoteMeta(inst))
		} else {
			b.WriteString(`([A-Za-z_][A-Za-z0-9_$']*)`)
			vars = append(vars, tok)
		}
		last = loc[1]
	}
	b.WriteString(regexp.QuoteMeta(s[last:]))
	b.WriteString("$")
	re := regexp.MustCompile(b.String())
	return func(goal string) bool {
		m := re.FindStringSubmatch(goal)
		if m == nil {
			return false
		}
		bound := map[string]string{}
		for i, name := range vars {
			if prev, ok := bound[name]; ok && prev != m[i+1] {
				return false
			}
			bound[name] = m[i+1]
		}
		// Distinct law variables must be distinct theorem variables.
		seen := map[string]string{}
		for name, val := range bound {
			if other, ok := seen[val]; ok && other != name {
				return false
			}
			seen[val] = name
		}
		return true
	}
}

// String renders an instance's laws for an artifact.
func (i Instance) String() string { return fmt.Sprintf("%s: %v", i.Decl.Name, i.Proved) }
