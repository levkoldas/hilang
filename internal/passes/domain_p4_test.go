package passes

import (
	"os/exec"
	"strconv"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/mech"
	"hilang/internal/domains/p4"
	"hilang/internal/pass"
)

func TestSwitchMarketPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/switch.hi")
	arts := runDomainPasses(t, m, "p4-parse-verify", "match-action-verify", "stateful-packet-verify", "whole-switch-verify",
		"ic-refinement-check", "monotonicity-infer", "payment-synth", "tie-break-verify")
	// The rate register counts 0..3 allowed packets.
	if n, _ := arts.get("stateful-packet-verify").items[0].get("result").get("register_states").uintValue(); n != 4 {
		t.Fatalf("register states %d", n)
	}
	// The verified switch lowers to P4 checked by p4test, or recorded as
	// skipped when p4test is not installed.
	ext := arts.get("whole-switch-verify").items[0].get("result").get("external")
	want := "skipped"
	if _, err := exec.LookPath("p4test"); err == nil {
		want = "passed"
	}
	if ext.get("tool").text != "p4test" || ext.get("status").text != want {
		t.Fatalf("external validation %+v, want p4test %s", ext, want)
	}
}

// --emit p4 compiles the verified pipeline to P4₁₆; the source passes the
// validator (p4test when installed) and keeps the tables' entries.
func TestEmitP4(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/switch.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := EmitDomain("p4", domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	src := string(out)
	for _, want := range []string{"#include <v1model.p4>", "parser P_impl(", "transition select(hdr.h_eth.v)", "2048 : s_ip;",
		"666 : a_deny();", "default_action = a_allow();", "register<bit<32>>(1) r_rate;", "recirculate_preserving_field_list(0);", ") main;"} {
		if !strings.Contains(src, want) {
			t.Fatalf("no %q in\n%s", want, src)
		}
	}
	if _, err := p4.ValidateP4(src); err != nil {
		t.Fatal(err)
	}
	broken := strings.Replace(src, "default_action = a_allow();", "default_action = a_missing();", 1)
	if _, err := p4.ValidateP4(broken); err == nil {
		t.Fatal("the validator accepts a table with an undeclared action")
	}
}

// payment-synth adds the critical-value payment as HILANG code: a winner
// pays the reserve or the second-highest bid, whichever is larger.
func TestPaymentSynthesisCode(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/switch.hi")
	res := runPass(t, &pass.Context{}, "payment-synth", m)
	after, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&after)
	pay := func(bids []int, i int) int64 {
		got, ok := v.Eval(&core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: "auction_payment"},
			{Kind: core.KVar, Name: "reserveAuction"}, mech.IntList(v, bids), {Kind: core.KLit, Name: "int", Text: strconv.Itoa(i)}}})
		if !ok {
			t.Fatalf("auction_payment %v %d does not evaluate", bids, i)
		}
		return got.Int
	}
	if p := pay([]int{5, 3, 1}, 0); p != 3 {
		t.Fatalf("the winner of 5 3 1 pays %d, want 3", p)
	}
	if p := pay([]int{5, 1, 0}, 0); p != 2 {
		t.Fatalf("the winner of 5 1 0 pays %d, want the reserve 2", p)
	}
	if p := pay([]int{5, 3, 1}, 1); p != 0 {
		t.Fatalf("a loser pays %d", p)
	}
}

func TestSwitchMarketRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, code, at string }{
		{"p4_loop", "p4-parse-verify", p4.DiagCode, `{ name := "main",…`},
		{"p4_policy", "match-action-verify", p4.DiagCode, `{ field := "dst", value := 666, decision := Dropped }`},
		{"p4_stateful", "stateful-packet-verify", p4.DiagCode, `{ field := "dst", value := 5, decision := ForwardedTo 1 }`},
		{"p4_parse_drop", "whole-switch-verify", p4.DiagCode, `{ field := "proto", value := 99, decision := ForwardedTo 1 }`},
		{"mech_firstprice", "ic-refinement-check", mech.DiagCode, `{ bidders := 2…`},
		{"mech_nonmonotone", "monotonicity-infer", mech.DiagCode, `{ bidders := 2…`},
		{"mech_ties", "tie-break-verify", mech.DiagCode, `{ bidders := 2…`},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, c.code, c.at)
	}
}
