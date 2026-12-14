// Package splice adds generated HILANG code to a module. A domain transform
// that lowers a description to code writes the code as HILANG source; the
// source is elaborated and kernel-checked like any module (its functions
// type-checked, its theorems proved), and its declarations are added to the
// module the transform rewrites, together with the library declarations
// they reach that the module does not have yet. The registry then re-admits
// the rewritten module through the kernel.
package splice

import (
	"fmt"
	"reflect"
	"strings"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/std"
)

// Elaborate elaborates and kernel-checks generated source.
func Elaborate(src string) (core.ModuleData, error) {
	b := []byte(src)
	m, err := core.Elaborate(b, hash.Bytes(b))
	if err != nil {
		return core.ModuleData{}, fmt.Errorf("generated code: %w", err)
	}
	md, err := core.CheckAndDecode(m, nil)
	if err != nil {
		return core.ModuleData{}, fmt.Errorf("generated code: %w", err)
	}
	return md, nil
}

// Add appends gen's declarations to md: every library declaration md does
// not have, and every generated declaration, its spans moved to span (the
// description it was generated from). A generated name md already defines
// is an error. It returns the generated names in order.
func Add(md *core.ModuleData, gen core.ModuleData, span ir.Span) ([]string, error) {
	have := make(map[string]bool, len(md.Decls))
	for i := range md.Decls {
		have[md.Decls[i].Kind+" "+md.Decls[i].Name] = true
	}
	var added []string
	for _, d := range gen.Decls {
		key := d.Kind + " " + d.Name
		if strings.HasPrefix(d.Name, std.Prefix) {
			if !have[key] {
				md.Decls = append(md.Decls, d)
				have[key] = true
			}
			continue
		}
		if d.Kind == "import" {
			continue
		}
		if d.Kind != "fn" && d.Kind != "theorem" {
			// An imported effect or type keeps its own name.
			if !have[key] {
				md.Decls = append(md.Decls, d)
				have[key] = true
			}
			continue
		}
		if have[key] || haveName(md, d.Name) {
			return nil, core.Diagnostic{Code: "domain-splice", Span: span,
				Message: fmt.Sprintf("generated declaration %s would redefine one of the module", d.Name)}
		}
		moveSpans(reflect.ValueOf(&d), span, map[uintptr]bool{})
		md.Decls = append(md.Decls, d)
		have[key] = true
		added = append(added, d.Name)
	}
	return added, nil
}

func haveName(md *core.ModuleData, name string) bool {
	for i := range md.Decls {
		if md.Decls[i].Name == name {
			return true
		}
	}
	return false
}

var spanType = reflect.TypeOf(ir.Span{})

// moveSpans sets every span reachable from v to span. Shared subterms are
// visited once.
func moveSpans(v reflect.Value, span ir.Span, seen map[uintptr]bool) {
	switch v.Kind() {
	case reflect.Pointer:
		if v.IsNil() || seen[v.Pointer()] {
			return
		}
		seen[v.Pointer()] = true
		moveSpans(v.Elem(), span, seen)
	case reflect.Struct:
		if v.Type() == spanType {
			if v.CanSet() {
				v.Set(reflect.ValueOf(span))
			}
			return
		}
		for i := range v.NumField() {
			moveSpans(v.Field(i), span, seen)
		}
	case reflect.Slice:
		for i := range v.Len() {
			moveSpans(v.Index(i), span, seen)
		}
	case reflect.Map:
		for _, k := range v.MapKeys() {
			e := reflect.New(v.Type().Elem()).Elem()
			e.Set(v.MapIndex(k))
			moveSpans(e, span, seen)
			v.SetMapIndex(k, e)
		}
	}
}
