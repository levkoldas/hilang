package passes

import (
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/bdi"
	"hilang/internal/domains/llm"
	"hilang/internal/domains/splice"
	"hilang/internal/ir"
)

func bdiDecl(a bdi.Agent) string   { return a.Decl }
func llmDecl(g llm.Program) string { return g.Decl }

// agents keeps the agents with a consistent belief base.
func agents(v *domains.View) ([]bdi.Agent, error) {
	as, err := bdi.Extract(v)
	if err != nil {
		return nil, err
	}
	for _, a := range as {
		if _, err := a.Consistent(); err != nil {
			return nil, err
		}
	}
	return as, nil
}

// llmWith keeps the programs that have what a pass reads.
func llmWith(keep func(llm.Program) bool) func(*domains.View) ([]llm.Program, error) {
	return func(v *domains.View) ([]llm.Program, error) {
		gs, err := llm.Extract(v)
		if err != nil {
			return nil, err
		}
		return slices.DeleteFunc(gs, func(g llm.Program) bool { return !keep(g) }), nil
	}
}

var (
	llmSchemas   = llmWith(func(g llm.Program) bool { return len(g.Schemas) > 0 })
	llmPrompts   = llmWith(func(g llm.Program) bool { return len(g.Prompts) > 0 })
	llmGuards    = llmWith(func(g llm.Program) bool { return len(g.Shields)+len(g.Proposals) > 0 })
	llmTemplates = llmWith(func(g llm.Program) bool { return len(g.Fills) > 0 })
)

// checkedSchemas checks every schema of a program and its decoder:
// satisfiable, and the decoding mask accepts the schema's witness and
// rejects it truncated.
func checkedSchemas(g llm.Program) (map[string]any, error) {
	out := map[string]any{}
	for _, n := range slices.Sorted(maps.Keys(g.Schemas)) {
		sc := g.Schemas[n]
		loose, err := sc.CheckSchema()
		if err != nil {
			return nil, err
		}
		mask, _ := sc.Decoder()
		w := sc.Witness()
		if err := sc.Validate(w); err != nil {
			return nil, domains.Diagnostic(llm.DiagCode, sc.Span, "schema %s: the decoder's witness %s is invalid: %v", n, w, err)
		}
		if !mask.Accepts(w) || mask.Accepts(w[:len(w)-1]) {
			return nil, domains.Diagnostic(llm.DiagCode, sc.Span, "schema %s: the decoding mask disagrees with its witness %s", n, w)
		}
		out[n] = map[string]any{"under_constrained": loose, "witness": w}
	}
	return out, nil
}

var gbnfRule = regexp.MustCompile(`(?m)^([a-z0-9-]+) ::= `)
var gbnfRef = regexp.MustCompile(`(?:^| )([a-z][a-z0-9-]*-[a-z0-9]+)(?: |$)`)

// validGBNF checks a grammar structurally: every rule defined once and
// every rule reference defined.
func validGBNF(src string) error {
	defined := map[string]bool{}
	for _, m := range gbnfRule.FindAllStringSubmatch(src, -1) {
		if defined[m[1]] {
			return fmt.Errorf("rule %s is defined twice", m[1])
		}
		defined[m[1]] = true
	}
	for _, line := range strings.Split(strings.TrimSpace(src), "\n") {
		_, rhs, ok := strings.Cut(line, " ::= ")
		if !ok {
			return fmt.Errorf("line %q is not a rule", line)
		}
		for _, tok := range strings.Fields(rhs) {
			if m := gbnfRef.FindStringSubmatch(" " + tok + " "); m != nil && !defined[m[1]] {
				return fmt.Errorf("rule %s is not defined", m[1])
			}
		}
	}
	return nil
}

// evalArgs is the CORE call of fn on literal arguments.
func evalArgs(fn string, args ...any) *core.Term {
	terms := []*core.Term{{Kind: core.KVar, Name: fn}}
	for _, a := range args {
		switch x := a.(type) {
		case int64:
			terms = append(terms, &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(x, 10)})
		case string:
			terms = append(terms, &core.Term{Kind: core.KLit, Name: "string", Text: x})
		}
	}
	return &core.Term{Kind: core.KApp, Args: terms}
}

// spliceChecked adds generated sources to a copy of the module and runs
// check on the view of the result before recording it.
func spliceChecked(v *domains.View, srcs []string, spans []ir.Span, check func(*domains.View) error) (*core.ModuleData, []string, error) {
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	var names []string
	for i, src := range srcs {
		gen, err := splice.Elaborate(src)
		if err != nil {
			return nil, nil, err
		}
		added, err := splice.Add(&out, gen, spans[i])
		if err != nil {
			return nil, nil, err
		}
		names = append(names, added...)
	}
	return &out, names, check(domains.Load(&out))
}

// The BDI and language-model passes (§27.3) read the std::bdi BDI and
// std::llm LLM operations.
var bdiDomain = domainTable{
	location: "internal/domains/bdi",
	effects:  []string{"BDI", "LLM"},
	passes: map[string]domainPass{
		"belief-consistency": {class: Check, run: eachOf(bdi.Extract, bdiDecl, func(_ *domains.View, a bdi.Agent) (any, error) {
			return a.Consistent()
		})},
		"bdi-plan-check": {class: Check, run: eachOf(agents, bdiDecl, func(_ *domains.View, a bdi.Agent) (any, error) {
			return a.Select()
		})},
		"goal-refinement-check": {class: Check, run: eachOf(agents, bdiDecl, func(_ *domains.View, a bdi.Agent) (any, error) {
			return a.CheckRefinement()
		})},
		"plan-selection-verify": {class: Check, run: eachOf(agents, bdiDecl, func(_ *domains.View, a bdi.Agent) (any, error) {
			sel, err := a.Select()
			if err != nil {
				return nil, err
			}
			return sel, a.CheckShield(sel)
		})},
		"agent-session-check": {class: Check, run: eachOf(agents, bdiDecl, func(_ *domains.View, a bdi.Agent) (any, error) {
			return a.CheckSessions()
		})},
		"llm-schema-check": {class: Check, run: eachOf(llmSchemas, llmDecl, func(_ *domains.View, g llm.Program) (any, error) {
			return checkedSchemas(g)
		})},
		"constrained-decode-lower": {class: Artifact, run: eachOf(llmSchemas, llmDecl, func(_ *domains.View, g llm.Program) (any, error) {
			src, err := llmGrammar(g)
			if err != nil {
				return nil, err
			}
			return map[string]any{"grammar": src}, nil
		})},
		"token-grade": {class: Report, run: reportOf(llmPrompts, llmDecl, func(_ *domains.View, g llm.Program) (any, error) {
			counts, cost := g.Grade()
			return map[string]any{"tokens": counts, "cost_micro_dollars": cost}, nil
		})},
		"kv-cache-plan": {class: Report, run: reportOf(llmPrompts, llmDecl, func(_ *domains.View, g llm.Program) (any, error) {
			reuse, saved := g.PlanCache()
			return map[string]any{"reused_tokens": reuse, "saved": saved}, nil
		})},
		"output-verify":    {class: Transform, run: outputVerify},
		"llm-shield-check": {class: Transform, run: llmShield},
		"prompt-template-typecheck": {class: Check, run: eachOf(llmTemplates, llmDecl, func(_ *domains.View, g llm.Program) (any, error) {
			out := map[string]any{}
			for i, f := range g.Fills {
				r, err := g.Render(f)
				if err != nil {
					return nil, err
				}
				out[fmt.Sprintf("%s#%d", f.Template, i)] = r
			}
			return out, nil
		})},
	},
	emitters: map[string]domainEmitter{
		// The constrained-decoding grammars (GBNF) of every schema,
		// emitted once each schema is satisfiable, its mask agrees with
		// its witness and the grammar is well formed.
		"llm-grammar": func(v *domains.View) ([]byte, error) {
			gs, err := llmSchemas(v)
			if err != nil {
				return nil, err
			}
			if len(gs) == 0 {
				return nil, fmt.Errorf("--emit llm-grammar needs a std::llm schema")
			}
			var b strings.Builder
			for _, g := range gs {
				src, err := llmGrammar(g)
				if err != nil {
					return nil, err
				}
				b.WriteString(src)
			}
			return []byte(b.String()), nil
		},
	},
}

// llmGrammar is the validated GBNF of a program's schemas.
func llmGrammar(g llm.Program) (string, error) {
	if _, err := checkedSchemas(g); err != nil {
		return "", err
	}
	var b strings.Builder
	for _, n := range slices.Sorted(maps.Keys(g.Schemas)) {
		b.WriteString(g.Schemas[n].GBNF())
	}
	if err := validGBNF(b.String()); err != nil {
		return "", domains.Diagnostic(llm.DiagCode, g.Span, "%s: the decoding grammar is invalid: %v", g.Decl, err)
	}
	return b.String(), nil
}

// outputVerify adds each schema's refinement as a HILANG validator
// (llm.Schema.ValidatorSource) and re-checks every generated output: it
// must parse as an object of its schema, and the validator, evaluated on
// the output's fields, must accept it.
func outputVerify(v *domains.View) (domainOutcome, bool, error) {
	gs, err := llmSchemas(v)
	if err != nil || len(gs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	var srcs []string
	var spans []ir.Span
	validators := map[string]string{}
	for _, g := range gs {
		if _, err := checkedSchemas(g); err != nil {
			return domainOutcome{}, true, err
		}
		for _, n := range slices.Sorted(maps.Keys(g.Schemas)) {
			src, name, err := g.Schemas[n].ValidatorSource()
			if err != nil {
				return domainOutcome{}, true, err
			}
			srcs, spans, validators[n] = append(srcs, src), append(spans, g.Schemas[n].Span), name
		}
	}
	checked := 0
	md, names, err := spliceChecked(v, srcs, spans, func(out *domains.View) error {
		for _, g := range gs {
			for _, o := range g.Outputs {
				sc, ok := g.Schemas[o.Schema]
				if !ok {
					return domains.Diagnostic(llm.DiagCode, o.Span, "%s: output for unknown schema %s", g.Decl, o.Schema)
				}
				vals, err := sc.Values(o.Text)
				if err != nil {
					return domains.Diagnostic(llm.DiagCode, o.Span, "%s: %v", g.Decl, err)
				}
				if mask, _ := sc.Decoder(); !mask.Accepts(o.Text) {
					return domains.Diagnostic(llm.DiagCode, o.Span, "%s: output %s is outside the decoding grammar", g.Decl, o.Text)
				}
				res, ok := out.Eval(evalArgs(validators[o.Schema], vals...))
				if !ok || res.Kind != domains.VBool || !res.Bool {
					return domains.Diagnostic(llm.DiagCode, o.Span, "%s: the validator %s rejects output %s", g.Decl, validators[o.Schema], o.Text)
				}
				checked++
			}
		}
		return nil
	})
	if err != nil {
		return domainOutcome{}, true, err
	}
	return domainOutcome{artifact: map[string]any{"validators": names, "outputs": uint64(checked)}, module: md}, true, nil
}

// llmShield adds the action shield as HILANG code (llm.Program.ShieldSource)
// and checks it decides every proposal as the guards do.
func llmShield(v *domains.View) (domainOutcome, bool, error) {
	gs, err := llmGuards(v)
	if err != nil || len(gs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	var srcs []string
	var spans []ir.Span
	for _, g := range gs {
		src, _ := g.ShieldSource()
		srcs, spans = append(srcs, src), append(spans, g.Span)
	}
	record := make([]any, 0, len(gs))
	md, _, err := spliceChecked(v, srcs, spans, func(out *domains.View) error {
		for _, g := range gs {
			verdicts := g.Shield()
			_, fn := g.ShieldSource()
			for _, p := range g.Proposals {
				key := p.Verb
				if p.Amount != 0 {
					key = fmt.Sprintf("%s %d", p.Verb, p.Amount)
				}
				res, ok := out.Eval(evalArgs(fn, p.Verb, p.Amount))
				if !ok || res.Kind != domains.VBool || res.Bool != (verdicts[key] == "allow") {
					return domains.Diagnostic(llm.DiagCode, p.Span, "%s: the generated shield %s disagrees with the guards on %s", g.Decl, fn, key)
				}
			}
			record = append(record, map[string]any{"decl": g.Decl, "function": fn, "result": verdicts})
		}
		return nil
	})
	if err != nil {
		return domainOutcome{}, true, err
	}
	return domainOutcome{artifact: record, module: md}, true, nil
}
