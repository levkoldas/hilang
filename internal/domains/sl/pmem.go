package sl

import (
	"fmt"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// PmemEffect is the effect whose operations pmem-check reads, by its
// qualified name (a module that opens std::pmem names it Pmem).
const PmemEffect = "std::pmem::Pmem"

// PStep is one persistent-memory operation.
type PStep struct {
	Op   string // store, flush, fence
	Cell int
	Val  int64
	Span ir.Span
}

// Persistent is a function performing std::pmem operations under a
// recovery contract.
type Persistent struct {
	Decl      *core.Decl
	Steps     []PStep
	Initial   []int64
	recover   domains.Value
	invariant domains.Value
	ev        *domains.Evaluator
}

// ExtractPmem reads the @[pmem(recovery)] functions.
func ExtractPmem(v *domains.View) ([]Persistent, error) {
	traces := map[string]domains.Trace{}
	for _, t := range v.Events("Pmem", PmemEffect) {
		traces[t.Decl] = t
	}
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Persistent
	for _, d := range v.Attributed("pmem") {
		var name string
		for _, a := range d.Attributes {
			if domains.AttributeName(a) == "pmem" {
				if args := domains.AttributeArgs(a); len(args) == 1 {
					name = args[0]
				}
			}
		}
		rd := v.Decl(name)
		if rd == nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "@[pmem(%s)]: no recovery constant %s", name, name)
		}
		val, ok := v.Eval(&core.Term{Kind: core.KVar, Name: rd.Name, Type: rd.Result, Span: rd.Span})
		if !ok {
			return nil, domains.Diagnostic(DiagCode, rd.Span, "%s is not a constant std::pmem Recovery", rd.Name)
		}
		p := Persistent{Decl: d, ev: v.Evaluator()}
		iv, err := r.Field(val, "initial", rd.Span)
		if err != nil {
			return nil, err
		}
		if p.Initial, err = r.Ints(iv, rd.Span, "initial"); err != nil {
			return nil, err
		}
		if p.recover, err = r.Field(val, "recover", rd.Span); err != nil {
			return nil, err
		}
		if p.invariant, err = r.Field(val, "invariant", rd.Span); err != nil {
			return nil, err
		}
		for _, ev := range traces[d.Name].Events {
			if len(ev.Guards) > 0 {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: a persistent operation under a conditional is outside the checked fragment", d.Name)
			}
			s := PStep{Op: ev.Op, Span: ev.Span}
			if ev.Op == "store" || ev.Op == "flush" {
				c, err := r.Int(ev.Values[0], ev.Span, "cell")
				if err != nil {
					return nil, err
				}
				if c < 0 || int(c) >= len(p.Initial) {
					return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: cell %d is outside the region's %d cells", d.Name, c, len(p.Initial))
				}
				s.Cell = int(c)
			}
			if ev.Op == "store" {
				if s.Val, err = r.Int(ev.Values[1], ev.Span, "stored value"); err != nil {
					return nil, err
				}
			}
			p.Steps = append(p.Steps, s)
		}
		out = append(out, p)
	}
	return out, nil
}

// CheckCrashes enumerates every crash point — before the first operation,
// between any two, after the last — and every persistent state the cache
// can leave there (pmem-check): a cell keeps its last durable value or any
// value stored to it since, in store order (a store becomes durable once a
// flush of its cell is followed by a fence, and may become durable
// earlier by eviction). Each state is recovered with the program's
// `recover` and must satisfy its `invariant`; a state that does not is
// rejected at the operation the crash follows. It returns the number of
// crash states checked.
func (p Persistent) CheckCrashes() (int, error) {
	durable := slices.Clone(p.Initial)
	pending := make([][]int64, len(durable)) // values stored since the cell was last durable
	flushed := make([]int, len(durable))     // index into pending of the last flushed store
	isFlushed := make([]bool, len(durable))
	states := 0
	check := func(after ir.Span, what string) error {
		options := make([][]int64, len(durable))
		for c := range durable {
			options[c] = append([]int64{durable[c]}, pending[c]...)
		}
		state := make([]int64, len(durable))
		var rec func(c int) error
		rec = func(c int) error {
			if c == len(durable) {
				states++
				rv, ok := p.ev.Apply(p.recover, domains.IntList(state))
				if !ok {
					return domains.Diagnostic(DiagCode, after, "%s: recover does not evaluate on %v", p.Decl.Name, state)
				}
				iv, ok := p.ev.Apply(p.invariant, rv)
				if !ok || iv.Kind != domains.VBool {
					return domains.Diagnostic(DiagCode, after, "%s: the invariant does not evaluate on the recovered %v", p.Decl.Name, state)
				}
				if !iv.Bool {
					return domains.Diagnostic(DiagCode, after, "%s: a crash %s can leave %v, whose recovery breaks the invariant", p.Decl.Name, what, state)
				}
				return nil
			}
			for _, x := range options[c] {
				state[c] = x
				if err := rec(c + 1); err != nil {
					return err
				}
			}
			return nil
		}
		return rec(0)
	}
	if err := check(p.Decl.Span, "before the first operation"); err != nil {
		return states, err
	}
	for _, s := range p.Steps {
		switch s.Op {
		case "store":
			pending[s.Cell] = append(pending[s.Cell], s.Val)
		case "flush":
			if n := len(pending[s.Cell]); n > 0 {
				flushed[s.Cell], isFlushed[s.Cell] = n-1, true
			}
		case "fence":
			for c := range durable {
				if isFlushed[c] {
					// Every store up to the flushed one is now durable; later
					// ones remain pending.
					k := flushed[c]
					durable[c] = pending[c][k]
					pending[c] = slices.Clone(pending[c][k+1:])
					isFlushed[c] = false
				}
			}
		default:
			return states, domains.Diagnostic(DiagCode, s.Span, "%s: %s is not a std::pmem operation", p.Decl.Name, s.Op)
		}
		if err := check(s.Span, fmt.Sprintf("after this %s", s.Op)); err != nil {
			return states, err
		}
	}
	return states, nil
}
