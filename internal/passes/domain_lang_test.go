package passes

import (
	"errors"
	"os"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains/lang"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
)

func TestLanguageMechanismPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/language.hi")
	arts := runDomainPasses(t, m, "borrow-check", "deny-cap-check", "comptime-eval", "dispatch-coherence",
		"platform-boundary-check", "opaque-refine", "component-export")
	b := arts.get("borrow-check").items
	if len(b) != 1 || b[0].get("Owner").text != "a" || b[0].get("OwnerType").text != "Array<Int>" {
		t.Fatalf("borrows %+v", b)
	}
	c := arts.get("deny-cap-check").items
	if len(c) != 1 || c[0].get("Name").text != "buf" || c[0].get("Mode").text != "Iso" {
		t.Fatalf("capabilities %+v", c)
	}
	f := arts.get("comptime-eval").items
	if len(f) != 1 || f[0].get("Value").text != "144" {
		t.Fatalf("folded %+v", f)
	}
	if insts := arts.get("dispatch-coherence").get("Shape").items; len(insts) != 2 {
		t.Fatalf("Shape instances %+v", insts)
	}
	if p := arts.get("platform-boundary-check").items; len(p) != 1 || p[0].get("Used").items[0].text != "Console.log" {
		t.Fatalf("platforms %+v", p)
	}
	if o := arts.get("opaque-refine").items; len(o) != 1 || len(o[0].get("Interface").items) != 3 {
		t.Fatalf("opaque %+v", o)
	}
	if w := arts.get("component-export").get("wit").text; !strings.Contains(w, "scale: func(x: s64, k: s64) -> s64;") {
		t.Fatalf("wit %q", w)
	}
}

// comptime-eval replaces the call with its value in CORE the kernel
// re-admits.
func TestComptimeEvalFoldsCall(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/language.hi")
	res := runPass(t, &pass.Context{}, "comptime-eval", m)
	if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
		t.Fatalf("comptime-eval: %s %s (%s)", res.Status, res.Relation, res.Reason)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range md.Decls {
		if d.Name == "staged" && (d.Body.Kind != core.KLit || d.Body.Text != "144") {
			t.Fatalf("staged = %s", d.Body)
		}
	}
}

func TestLanguageMechanismRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/refcap_alias.hi", "deny-cap-check", lang.DiagCode, "buf")
	rejectedAt(t, "../../testdata/reject/refcap_send.hi", "deny-cap-check", lang.DiagCode, "Ref.mk n")
	rejectedAt(t, "../../testdata/reject/platform_escape.hi", "platform-boundary-check", lang.DiagCode, "perform now(())")
	rejectedAt(t, "../../testdata/reject/opaque_ctor.hi", "opaque-refine", lang.DiagCode, "Pos.mk")
}

// frontendRejectedAt requires elaboration of a testdata program to fail
// with a diagnostic at the source text want.
func frontendRejectedAt(t *testing.T, path, want string) {
	t.Helper()
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = core.Elaborate(src, hash.Bytes(src))
	var d core.Diagnostic
	if !errors.As(err, &d) {
		t.Fatalf("%s: %v, want a diagnostic", path, err)
	}
	if got := string(src[d.Span.Lo:d.Span.Hi]); !strings.HasPrefix(got, want) {
		t.Fatalf("%s: rejected at %q, want %q (%v)", path, got, want, err)
	}
}

// An escaping view and overlapping instances are rejected while the
// program is elaborated; borrow-check and dispatch-coherence re-check the
// admitted CORE and reject the same faults in a module that carries them.
func TestBorrowAndDispatchRecheck(t *testing.T) {
	frontendRejectedAt(t, "../../testdata/reject/borrow_escape.hi", "borrow a in { keep a }")
	frontendRejectedAt(t, "../../testdata/reject/dispatch_overlap.hi", "instance sizeB")

	tampered := func(edit func(md *core.ModuleData)) ir.Module {
		m := coreModuleFrom(t, "../../testdata/language.hi")
		md, err := core.DecodeData(m.Data)
		if err != nil {
			t.Fatal(err)
		}
		edit(&md)
		data := core.Encode(md)
		return ir.Module{IR: m.IR, Data: data, Hash: pass.Address(data)}
	}
	var borrowSpan ir.Span
	escaping := tampered(func(md *core.ModuleData) {
		for i := range md.Decls {
			if md.Decls[i].Name != "borrowed" {
				continue
			}
			var find func(x *core.Term)
			find = func(x *core.Term) {
				if x == nil {
					return
				}
				if x.Kind == core.KBorrow {
					x.Type = &core.Term{Kind: core.KCon, Name: "View", Args: []*core.Term{core.ArrayOf(&core.Term{Kind: core.KCon, Name: "Int"})}}
					borrowSpan = x.Span
				}
				for _, a := range x.Args {
					find(a)
				}
			}
			find(md.Decls[i].Body)
		}
	})
	expectDiagnostic(t, "borrow-check", escaping, borrowSpan)
	var instSpan ir.Span
	overlapping := tampered(func(md *core.ModuleData) {
		for i := range md.Decls {
			if md.Decls[i].Name == "instShapeCircle" {
				dup := md.Decls[i]
				dup.Name = "instShapeCircle2"
				dup.Span = ir.Span{Lo: md.Decls[i].Span.Lo + 1, Hi: md.Decls[i].Span.Hi}
				instSpan = dup.Span
				md.Decls = append(md.Decls, dup)
				return
			}
		}
	})
	expectDiagnostic(t, "dispatch-coherence", overlapping, instSpan)
}

func expectDiagnostic(t *testing.T, name string, m ir.Module, span ir.Span) {
	t.Helper()
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	p, _ := r.Get(name)
	_, err = pass.Execute(&pass.Context{}, p, m)
	var d core.Diagnostic
	if !errors.As(err, &d) || d.Code != lang.DiagCode || d.Span != span {
		t.Fatalf("%s: %v, want a %s diagnostic at %v", name, err, lang.DiagCode, span)
	}
}
