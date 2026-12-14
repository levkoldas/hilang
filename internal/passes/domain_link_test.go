package passes

import (
	"errors"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/link"
)

func TestLinkSchedulingPasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/linked.hi"), "mold-link", "bisection-link-verify",
		"scheduler-combinatorial", "rl-suggest-validate")
	if n, _ := arts.get("mold-link").get("relocations").uintValue(); n == 0 {
		t.Fatalf("no relocation verified: %+v", arts.get("mold-link"))
	}
	if n, _ := arts.get("bisection-link-verify").get("functions").uintValue(); n < 2 {
		t.Fatalf("functions %d", n)
	}
	solved := 0
	for name, r := range arts.get("scheduler-combinatorial").fields {
		if name == "regions_beyond_exact" {
			continue
		}
		opt, _ := r.get("optimal_cycles").uintValue()
		list, _ := r.get("list_cycles").uintValue()
		if opt > list {
			t.Fatalf("%s: optimum %d above the list schedule %d", name, opt, list)
		}
		solved++
	}
	if solved == 0 {
		t.Fatal("no scheduling region of poly was solved exactly")
	}
	if acc, _ := arts.get("rl-suggest-validate").get("policy").get("accepted").uintValue(); acc == 0 {
		t.Fatalf("policy %+v", arts.get("rl-suggest-validate").get("policy"))
	}
}

// The compiler never lays out code that fails revalidation, so the
// negative test tampers with the linked image: a flipped byte inside a
// function is found by the bisection, a changed manifest note by the note
// check.
func TestLinkRevalidationRejectsTamperedImage(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/linked.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	g, ok, err := link.Extract(domains.Load(&md))
	if err != nil || !ok {
		t.Fatal(ok, err)
	}
	if _, err := g.Revalidate(); err != nil {
		t.Fatal(err)
	}
	text := g.Inputs[0].Sections[g.Inputs[0].Section(".text")].Data
	for _, tamper := range []struct {
		name string
		find []byte
	}{{"code", text[len(text)/2 : len(text)/2+8]}, {"manifest", g.Manifest}} {
		t.Run(tamper.name, func(t *testing.T) {
			bad := *g
			bad.Image = append([]byte(nil), g.Image...)
			i := indexOf(bad.Image, tamper.find)
			if i < 0 {
				t.Fatalf("%s bytes not found in the image", tamper.name)
			}
			bad.Image[i+len(tamper.find)-1] ^= 0xff
			_, err := bad.Revalidate()
			var d core.Diagnostic
			if !errors.As(err, &d) || d.Code != link.DiagCode {
				t.Fatalf("tampered %s: %v", tamper.name, err)
			}
		})
	}
}

func indexOf(b, sub []byte) int {
	for i := 0; i+len(sub) <= len(b); i++ {
		if string(b[i:i+len(sub)]) == string(sub) {
			return i
		}
	}
	return -1
}
