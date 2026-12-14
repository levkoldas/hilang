package backend

import (
	"errors"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/ir"
)

func hLit(v uint64) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "nat", Value: v}
}

func hVar(name string) *core.Term {
	return &core.Term{Kind: core.KVar, Name: name}
}

func hPrim(name string, args ...*core.Term) *core.Term {
	return &core.Term{Kind: core.KPrim, Name: name, Args: args}
}

func hPerform(name string, args ...*core.Term) *core.Term {
	return &core.Term{Kind: core.KPerform, Name: name, Args: args}
}

func hHandle(body *core.Term, handler string) *core.Term {
	return &core.Term{Kind: core.KHandle, Args: []*core.Term{body, hVar(handler)}}
}

func hResume(arg *core.Term) *core.Term {
	return &core.Term{Kind: core.KResume, Name: "k", Args: []*core.Term{arg}}
}

func hClause(name string, body *core.Term, patterns ...string) *core.Clause {
	c := &core.Clause{Name: name, Body: body}
	for _, p := range patterns {
		c.Patterns = append(c.Patterns, &core.Pattern{Kind: core.PatVar, Name: p})
	}
	return c
}

func hHandler(name string, clauses ...*core.Clause) *core.Decl {
	return &core.Decl{Kind: "handler", Name: name, Clauses: clauses}
}

func hModule(body *core.Term, handlers ...*core.Decl) core.ModuleData {
	decls := []core.Decl{{
		Kind:   "fn",
		Name:   "main",
		Params: []*core.Binding{{Name: "arg", Mult: ir.Unrestricted}},
		Body:   body,
	}}
	for _, h := range handlers {
		decls = append(decls, *h)
	}
	return core.ModuleData{Module: "handler_test", Decls: decls}
}

func hFunction(m *Module, name string) *Function {
	for i := range m.Functions {
		if m.Functions[i].Name == name {
			return &m.Functions[i]
		}
	}
	return nil
}

func hHasOp(fn *Function, op Opcode) bool {
	if fn == nil {
		return false
	}
	for _, blk := range fn.Blocks {
		for _, inst := range blk.Insts {
			if inst.Op == op {
				return true
			}
		}
	}
	return false
}

func hRun(t *testing.T, md core.ModuleData, arg uint64) uint64 {
	t.Helper()
	m, err := Build(md, X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := interpret(t, m, arg)
	var exit exitSignal
	if errors.As(err, &exit) {
		return exit.code
	}
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// A tail-resumptive clause runs in place: its body replaces the perform,
// with no call, allocation or yield check.
func TestTailResumptiveClauseRunsInPlace(t *testing.T) {
	md := hModule(
		hHandle(hPrim("+", hPerform("Get", hVar("arg")), hPerform("Get", hLit(2))), "h"),
		hHandler("h", hClause("Get", hResume(hPrim("+", hVar("x"), hLit(1))), "x")),
	)
	m, err := Build(md, X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	main := hFunction(m, "main$body")
	if !hHasOp(main, OpAdd) && !hHasOp(main, OpAddChecked) {
		t.Fatal("the clause body was not lowered into main")
	}
	if hHasOp(main, OpCall) || hHasOp(main, OpAlloc) {
		t.Fatal("an in-place clause called a function or allocated")
	}
	if got := hRun(t, md, 5); got != 9 {
		t.Fatalf("got %d, want (5+1)+(2+1) = 9", got)
	}
}

// One perform node used twice is two performs with their own
// continuations.
func TestSharedPerformNodeKeepsBothContinuations(t *testing.T) {
	site := hPerform("Get", hVar("arg"))
	body := hHandle(hPrim("+", site, site), "h")
	md := hModule(body, hHandler("h", hClause("Get", hResume(hPrim("+", hVar("x"), hLit(1))), "x")))
	if got := hRun(t, md, 5); got != 12 {
		t.Fatalf("two handled occurrences of the same node: got %d, want 12", got)
	}
}

// An abortive clause ends the handled computation with its value; the
// innermost handler of an operation handles it.
func TestAbortiveInnerHandlerWins(t *testing.T) {
	inner := hHandle(hPrim("+", hPerform("Get", hVar("arg")), hLit(1000)), "inner")
	sum := hPrim("+", inner, hPerform("Get", hLit(2)))
	md := hModule(
		hHandle(sum, "outer"),
		hHandler("outer", hClause("Get", hResume(hVar("x")), "x")),
		hHandler("inner", hClause("Get", hPrim("+", hVar("y"), hLit(10)), "y")),
	)
	if got := hRun(t, md, 5); got != 17 {
		t.Fatalf("got %d, want (5+10) + 2 = 17", got)
	}
}

// A clause that resumes twice runs the rest of the handled computation
// once per resume.
func TestNonTailResumeRunsTheContinuation(t *testing.T) {
	twice := hPrim("+", hResume(hLit(0)), hResume(hLit(1)))
	md := hModule(
		hHandle(hPrim("+", hPerform("Get", hVar("arg")), hLit(10)), "h"),
		&core.Decl{Kind: "handler", Name: "h", Modifiers: []string{"multishot"}, Clauses: []*core.Clause{hClause("Get", twice, "x")}},
	)
	if got := hRun(t, md, 5); got != 21 {
		t.Fatalf("got %d, want (0+10) + (1+10) = 21", got)
	}
}

func TestHandlerLoweringErrors(t *testing.T) {
	tests := []struct {
		name     string
		body     *core.Term
		handlers []*core.Decl
		want     string
	}{
		{
			name: "operation no handler declares",
			body: hPerform("Get", hLit(1)),
			want: "has no native lowering",
		},
		{
			name: "unknown handler",
			body: hHandle(hPerform("Get", hLit(1)), "missing"),
			handlers: []*core.Decl{
				hHandler("h", hClause("Get", hVar("x"), "x")),
			},
			want: `unknown handler "missing"`,
		},
		{
			name: "unhandled operation",
			body: hPrim("+", hPerform("Get", hLit(1)), hLit(1)),
			handlers: []*core.Decl{
				hHandler("h", hClause("Get", hVar("x"), "x")),
			},
			want: "performs Get",
		},
		{
			name: "perform arity",
			body: hHandle(hPerform("Get", hLit(1), hLit(2)), "h"),
			handlers: []*core.Decl{
				hHandler("h", hClause("Get", hVar("x"), "x")),
			},
			want: "Get is performed with 2 arguments; it takes 1",
		},
		{
			name: "resume outside clause",
			body: hResume(hLit(3)),
			want: "resume outside a handler clause",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Build(hModule(tt.body, tt.handlers...), X86_64, 0, nil)
			if err == nil {
				t.Fatal("Build succeeded unexpectedly")
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error %q does not contain %q", err, tt.want)
			}
		})
	}
}

// The built-in throw with no handler leaves the program with its value.
func TestBuiltinThrowExits(t *testing.T) {
	md := hModule(hPrim("+", hPerform("throw", hLit(9)), hLit(1)))
	if got := hRun(t, md, 0); got != 9 {
		t.Fatalf("throw 9 exited %d", got)
	}
}
