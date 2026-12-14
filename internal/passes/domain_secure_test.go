package passes

import (
	"errors"
	"slices"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/driver"
	"hilang/internal/domains/secure"
)

func TestSecureDriverPasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/secure.hi"), "secure-compile-verify", "contextual-eq-check", "capability-boundary-check")
	// summed and swapped ask twice: 3² contexts decide their equivalence.
	if n, _ := arts.get("contextual-eq-check").get("summed ≅ swapped").uintValue(); n != 9 {
		t.Fatalf("contexts %d, want 9", n)
	}
	// Every component in every context of the family: 9 + 9 + 3 runs.
	if n, _ := arts.get("secure-compile-verify").get("context_runs").uintValue(); n != 21 {
		t.Fatalf("context runs %d, want 21", n)
	}
	if n, _ := arts.get("capability-boundary-check").get("boundary_calls").uintValue(); n != 1 {
		t.Fatalf("boundary calls %d, want 1", n)
	}
	d := runDomainPasses(t, coreModuleFrom(t, "../../testdata/driver.hi"), "device-protocol-check", "driver-verify")
	states := d.get("driver-verify").items[0].get("result").get("states").items
	if len(states) != 6 || states[5].text != "idle" || states[3].text != "busy" {
		t.Fatalf("states %+v", states)
	}
}

func TestSecureDriverRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, code, at string }{
		{"driver_protocol.hi", "device-protocol-check", driver.DiagCode, "perform access(Write 0x1008 65)"},
		{"driver_goal.hi", "driver-verify", driver.DiagCode, "perform access(Write 0x1008 65)"},
		{"driver_window.hi", "driver-verify", driver.DiagCode, `{ name := "STATUS", address := 0x2000 }`},
		{"secure_equiv.hi", "contextual-eq-check", secure.DiagCode, "@[component]\n  @[equivalent(doubled)]\n  total fn summed…"},
		{"secure_boundary.hi", "capability-boundary-check", secure.DiagCode, "fs"},
	} {
		t.Run(c.file, func(t *testing.T) { domainCheckRejects(t, "reject/"+c.file, c.pass, c.code, c.at) })
	}
}

// A compilation that changes what a component asks is caught by
// secure-compile-verify (the compiler's own chain never does): swapped's
// second ask is redirected from x to 0.
func TestSecureCompileRejectsChangedTraces(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/secure.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	g, ok, err := secure.Extract(domains.Load(&md))
	if err != nil || !ok {
		t.Fatal(ok, err)
	}
	if _, err := g.VerifyTarget(&md); err != nil {
		t.Fatalf("the identity compilation: %v", err)
	}
	bad := md
	bad.Decls = slices.Clone(md.Decls)
	for i := range bad.Decls {
		if bad.Decls[i].Name != "swapped" {
			continue
		}
		body := *bad.Decls[i].Body // let x = ask(1) in let y = ask(x) in …
		inner := *body.Args[1]     // let y = ask(x) in …
		ask := *inner.Args[0]      // ask(x)
		ask.Args = []*core.Term{{Kind: core.KLit, Name: "int", Text: "0", Type: ask.Args[0].Type}}
		inner.Args = []*core.Term{&ask, inner.Args[1]}
		body.Args = []*core.Term{body.Args[0], &inner}
		bad.Decls[i].Body = &body
	}
	_, err = g.VerifyTarget(&bad)
	var d core.Diagnostic
	if !errors.As(err, &d) || d.Code != secure.DiagCode {
		t.Fatalf("a trace-changing compilation: %v", err)
	}
}
