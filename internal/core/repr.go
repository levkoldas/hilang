package core

import (
	"fmt"
	"math/bits"
	"strconv"
	"strings"
)

// Representation hints on data declarations (§3.3), validated against the
// constructors' refinements with the kernel prover:
//
//	@[repr(sentinel, n)]  a sum of one nullary and one unary constructor is
//	                      a single word; the nullary case is the value n,
//	                      which the payload refinement must exclude.
//	@[repr(packed, b)]    every constructor packs its tag and Int fields in
//	                      b ≤ 64 bits; each field's refinement must bound it
//	                      to its share (unsigned when it proves v ≥ 0).
//	@[repr(unboxed)]      a single constructor with a single field is
//	                      represented as that field.

// ReprHint is a validated representation hint.
type ReprHint struct {
	Kind  string // "sentinel", "packed", "unboxed"
	Value int64  // sentinel value or packed width
}

// ReprOf returns the validated representation hint of a data declaration.
func ReprOf(d *Decl) (*ReprHint, error) {
	var hint *ReprHint
	for _, a := range d.Attributes {
		args, ok := strings.CutPrefix(a, "repr(")
		if !ok {
			if a == "repr" {
				return nil, typeError(d.Span, "repr needs a representation: sentinel, packed or unboxed")
			}
			continue
		}
		if hint != nil {
			return nil, typeError(d.Span, "%s has more than one repr hint", d.Name)
		}
		parts := strings.Split(strings.TrimSuffix(args, ")"), ",")
		h := &ReprHint{Kind: strings.TrimSpace(parts[0])}
		switch h.Kind {
		case "sentinel", "packed":
			if len(parts) != 2 {
				return nil, typeError(d.Span, "repr(%s, n) takes one integer", h.Kind)
			}
			v, err := strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64)
			if err != nil {
				return nil, typeError(d.Span, "repr(%s, n): %v", h.Kind, err)
			}
			h.Value = v
		case "unboxed":
			if len(parts) != 1 {
				return nil, typeError(d.Span, "repr(unboxed) takes no arguments")
			}
		default:
			return nil, typeError(d.Span, "unknown representation %q", h.Kind)
		}
		hint = h
	}
	if hint == nil {
		return nil, nil
	}
	if d.Kind != "data" {
		return nil, typeError(d.Span, "repr hints apply to data declarations, not %s", d.Kind)
	}
	if err := checkRepr(d, hint); err != nil {
		return nil, typeError(d.Span, "repr(%s) of %s: %v", hint.Kind, d.Name, err)
	}
	return hint, nil
}

// fieldRefinement returns the refinement formula of an Int field with
// its bound variable renamed to v, or "" for an unrefined Int.
func fieldRefinement(t *Term) (string, error) {
	switch {
	case t != nil && t.Kind == KCon && t.Name == "Int":
		return "", nil
	case t != nil && t.Kind == KRefine && t.Formula != nil:
		f := t.Formula.String()
		if t.Name != "v" && t.Name != "" {
			f = renameFormulaVar(f, t.Name, "v")
		}
		return f, nil
	}
	return "", fmt.Errorf("field type %s is not an Int", t)
}

// renameFormulaVar renames whole-word occurrences of from.
func renameFormulaVar(f, from, to string) string {
	var b strings.Builder
	isWord := func(r byte) bool {
		return r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9'
	}
	for i := 0; i < len(f); {
		if strings.HasPrefix(f[i:], from) && (i == 0 || !isWord(f[i-1])) && (i+len(from) == len(f) || !isWord(f[i+len(from)])) {
			b.WriteString(to)
			i += len(from)
			continue
		}
		b.WriteByte(f[i])
		i++
	}
	return b.String()
}

func checkRepr(d *Decl, h *ReprHint) error {
	switch h.Kind {
	case "unboxed":
		if len(d.Ctors) != 1 {
			return fmt.Errorf("needs exactly one constructor, has %d", len(d.Ctors))
		}
		if fields, _ := ctorSignature(d.Ctors[0].Type); len(fields) != 1 {
			return fmt.Errorf("constructor %s needs exactly one field, has %d", d.Ctors[0].Name, len(fields))
		}
		return nil
	case "sentinel":
		var payload string
		nullary, unary := 0, 0
		for _, c := range d.Ctors {
			fields, _ := ctorSignature(c.Type)
			switch len(fields) {
			case 0:
				nullary++
			case 1:
				unary++
				f, err := fieldRefinement(fields[0])
				if err != nil {
					return err
				}
				payload = f
			default:
				return fmt.Errorf("constructor %s has %d fields", c.Name, len(fields))
			}
		}
		if nullary != 1 || unary != 1 {
			return fmt.Errorf("needs one nullary and one unary constructor")
		}
		if payload == "" {
			return fmt.Errorf("the payload is an unrefined Int, so no value is free for the sentinel")
		}
		goal := "v ≠ " + strconv.FormatInt(h.Value, 10)
		if !proves(goal, []string{payload}) {
			return fmt.Errorf("the refinement %s does not exclude the sentinel %d", payload, h.Value)
		}
		return nil
	case "packed":
		if h.Value < 1 || h.Value > 64 {
			return fmt.Errorf("width %d is outside 1..64", h.Value)
		}
		tagBits := int64(bits.Len(uint(len(d.Ctors) - 1)))
		for _, c := range d.Ctors {
			fields, _ := ctorSignature(c.Type)
			if len(fields) == 0 {
				continue
			}
			share := (h.Value - tagBits) / int64(len(fields))
			if share < 1 {
				return fmt.Errorf("constructor %s: %d fields do not fit beside a %d-bit tag", c.Name, len(fields), tagBits)
			}
			for i, f := range fields {
				phi, err := fieldRefinement(f)
				if err != nil {
					return fmt.Errorf("constructor %s field %d: %v", c.Name, i, err)
				}
				if phi == "" {
					return fmt.Errorf("constructor %s field %d is an unrefined Int and needs 64 bits", c.Name, i)
				}
				hi := int64(1) << share
				switch {
				case proves("v ≥ 0", []string{phi}) && proves(fmt.Sprintf("v < %d", hi), []string{phi}):
				case proves(fmt.Sprintf("v ≥ %d", -hi/2), []string{phi}) && proves(fmt.Sprintf("v < %d", hi/2), []string{phi}):
				default:
					return fmt.Errorf("constructor %s field %d: %s does not bound the value to %d bits", c.Name, i, phi, share)
				}
			}
		}
		return nil
	}
	return fmt.Errorf("unknown representation")
}

// ProvesNonNegative reports whether an Int field type's refinement proves
// it non-negative.
func ProvesNonNegative(t *Term) bool {
	f, err := fieldRefinement(t)
	return err == nil && f != "" && proves("v ≥ 0", []string{f})
}
