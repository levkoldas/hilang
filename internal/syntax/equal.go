package syntax

import (
	"fmt"
	"reflect"

	"hilang/internal/ir"
)

// TreeDiff compares the syntax trees of two parses, ignoring source
// positions and the source text itself: two parses of differently laid
// out but equivalent sources (such as a file and its formatting) have no
// difference. It returns a description of the first difference, or "".
func TreeDiff(a, b *File) string {
	type tree struct {
		Module     string
		Decls      []Decl
		Directives []Directive
		Comments   []Comment
		ProofNotes []string
		Attributes []Attribute
	}
	return valueDiff(
		reflect.ValueOf(tree{a.Module, a.Decls, a.Directives, a.Comments, a.ProofNotes, a.Attributes}),
		reflect.ValueOf(tree{b.Module, b.Decls, b.Directives, b.Comments, b.ProofNotes, b.Attributes}),
		"File")
}

var spanType = reflect.TypeFor[ir.Span]()

func valueDiff(a, b reflect.Value, path string) string {
	if a.Type() == spanType {
		return ""
	}
	switch a.Kind() {
	case reflect.Pointer:
		if a.IsNil() || b.IsNil() {
			if a.IsNil() != b.IsNil() {
				return path + ": present in one tree only"
			}
			return ""
		}
		return valueDiff(a.Elem(), b.Elem(), path)
	case reflect.Struct:
		for i := range a.NumField() {
			if d := valueDiff(a.Field(i), b.Field(i), path+"."+a.Type().Field(i).Name); d != "" {
				return d
			}
		}
		return ""
	case reflect.Slice:
		if a.Len() != b.Len() {
			return fmt.Sprintf("%s: %d elements != %d", path, a.Len(), b.Len())
		}
		for i := range a.Len() {
			if d := valueDiff(a.Index(i), b.Index(i), fmt.Sprintf("%s[%d]", path, i)); d != "" {
				return d
			}
		}
		return ""
	}
	if !a.Equal(b) {
		return fmt.Sprintf("%s: %v != %v", path, a.Interface(), b.Interface())
	}
	return ""
}
