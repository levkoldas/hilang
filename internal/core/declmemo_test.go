package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// The declaration memo never admits a declaration whose dependencies
// changed: a caller whose encoding is unchanged is checked again when a
// callee's signature changes or the callee disappears between payloads, and the module is rejected exactly as a fresh check rejects it.
func TestDeclMemoRechecksChangedDependencies(t *testing.T) {
	src := "module t::memo where\n" +
		"  fn g (x : Int) : {r : Int | r ≥ 0} = if x ≥ 0 then x else 0 - x\n" +
		"  fn f (x : Int) : {r : Int | r ≥ 0} = g x\n"
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		change func(*ModuleData)
		reject string
	}{
		{"callee signature", func(md *ModuleData) { declNamed(*md, "g").Result = con("Int") }, "f"},
		{"callee removed", func(md *ModuleData) {
			for i := range md.Decls {
				if md.Decls[i].Name == "g" {
					md.Decls = append(md.Decls[:i:i], md.Decls[i+1:]...)
					return
				}
			}
		}, "g"},
	} {
		var dec Decoder
		if _, err := CheckAndDecode(m, &dec); err != nil {
			t.Fatal(err)
		}
		md, err := DecodeData(m.Data)
		if err != nil {
			t.Fatal(err)
		}
		tc.change(&md)
		data := Encode(md)
		changed := ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)}
		fresh := checkModule(md)
		_, memo := CheckAndDecode(changed, &dec)
		if fresh == nil || memo == nil || !strings.Contains(memo.Error(), tc.reject) {
			t.Fatalf("%s: fresh check %v, memoized check %v; want both to reject %s", tc.name, fresh, memo, tc.reject)
		}
	}
}

// An unchanged environment admits unchanged declarations from the memo,
// and a payload differing in one declaration is still admitted.
func TestDeclMemoAdmitsUnchangedEnvironment(t *testing.T) {
	src := "module t::memo2 where\n" +
		"  fn g (x : Int) : {r : Int | r ≥ 0} = if x ≥ 0 then x else 0 - x\n" +
		"  fn f (x : Int) : {r : Int | r ≥ 0} = g x\n" +
		"  fn k (x : Int) : Int = x + 1\n"
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	var dec Decoder
	if _, err := CheckAndDecode(m, &dec); err != nil {
		t.Fatal(err)
	}
	md, _ := DecodeData(m.Data)
	d := declNamed(md, "k")
	body := *d.Body
	body.Span.Hi++
	d.Body = &body
	data := Encode(md)
	if _, err := CheckAndDecode(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)}, &dec); err != nil {
		t.Fatal(err)
	}
}
