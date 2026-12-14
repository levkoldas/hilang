package backend

import (
	"strings"
	"testing"
)

func TestVerifySSA(t *testing.T) {
	v := regValue
	const join, p1 = 5, 1
	phi := func(args ...PhiArg) Inst { return Inst{Op: OpPhi, Dst: v(9), Phi: args} }
	cases := []struct {
		name   string
		mutate func(*Function)
		want   string
	}{
		{"valid", func(*Function) {}, ""},
		{"duplicate label", func(fn *Function) { fn.Blocks[join].Label = fn.Blocks[0].Label }, "duplicate block label"},
		{"unknown target", func(fn *Function) { fn.Blocks[p1].Term.Then = "missing" }, "branch to unknown block"},
		{"redefinition", func(fn *Function) { fn.Blocks[join].Insts[0].Dst = v(3) }, "defined twice"},
		{"non-dominating def", func(fn *Function) { fn.Blocks[join].Term.Value = v(3) }, "does not dominate"},
		{"phi arity", func(fn *Function) {
			fn.Blocks[join].Insts = append([]Inst{phi(PhiArg{Pred: "p1", Value: v(0)})}, fn.Blocks[join].Insts...)
		}, "arguments for"},
		{"phi non-predecessor", func(fn *Function) {
			fn.Blocks[join].Insts = append([]Inst{phi(PhiArg{Pred: "p1", Value: v(0)}, PhiArg{Pred: "r", Value: v(0)})}, fn.Blocks[join].Insts...)
		}, "non-predecessor"},
		{"param load after code", func(fn *Function) {
			e := &fn.Blocks[0]
			e.Insts = append([]Inst{{Op: OpAdd, Dst: v(8), A: immediate(1), B: immediate(2)}}, e.Insts...)
		}, "entry head"},
		{"use before def", func(fn *Function) {
			b := &fn.Blocks[p1]
			b.Insts[0], b.Insts[1] = b.Insts[1], b.Insts[0]
		}, "before its definition"},
		{"extra operand", func(fn *Function) { fn.Blocks[join].Insts[0].D = v(0) }, "operand d"},
		{"missing return value", func(fn *Function) { fn.Blocks[join].Term.Value = Value{} }, "return value"},
		{"parameter range", func(fn *Function) { fn.Blocks[0].Insts[3].B = immediate(9) }, "parameter 9"},
		{"negative register", func(fn *Function) { fn.Blocks[join].Insts[0].A = v(-1) }, "negative"},
		{"stack slot in MIR", func(fn *Function) { fn.Blocks[join].Insts[0].A = Value{Kind: StackSlot, ID: 8} }, "operand a"},
		{"branch with else", func(fn *Function) { fn.Blocks[3].Term.Else = "r" }, "branch with targets"},
		{"secret index", func(fn *Function) { fn.Facts.Secret = []int{4} }, "secret parameter index 4"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fn := prFunction()
			tc.mutate(fn)
			err := verifySSA(fn)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("valid function rejected: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want error containing %q\n%s", err, tc.want, fn)
			}
		})
	}
}

func TestVerifyCallsArity(t *testing.T) {
	m := &Module{Functions: []Function{*prFunction(), {Name: "g", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)}}, Term: Term{Kind: TermReturn, Value: regValue(0)}},
	}}}}
	if err := verifyModuleSSA(m); err != nil {
		t.Fatalf("valid module rejected: %v", err)
	}
	call := &m.Functions[0].Blocks[1].Insts[1]
	call.Args = append(call.Args, immediate(1))
	if err := verifyModuleSSA(m); err == nil || !strings.Contains(err.Error(), "arity") {
		t.Fatalf("got %v, want arity error", err)
	}
	call.Target = "h"
	if err := verifyModuleSSA(m); err == nil || !strings.Contains(err.Error(), "unresolved") {
		t.Fatalf("got %v, want unresolved target", err)
	}
}
