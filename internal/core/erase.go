package core

import (
	"slices"

	"hilang/internal/ir"
)

// Proof erasure and module reports, outside admission: Check never runs
// them. A module's proofs are erased after the kernel admitted it, for
// code generation; the erasure pass's ProofErased relation re-derives the
// erased module from the admitted one (internal/pass).

// Stats reports the obligation and proof-erasure counts recorded in a module.
func Stats(m ir.Module) (obligations, proofsErased int) {
	md, err := Decode(m)
	if err != nil {
		return 0, 0
	}
	return len(md.Obligations), int(md.ProofsErased)
}

// Diagnostics returns the diagnostics carried by a module payload.
func Diagnostics(m ir.Module) []Diagnostic {
	md, err := Decode(m)
	if err != nil {
		return nil
	}
	return append([]Diagnostic(nil), md.Diagnostics...)
}

// EraseProofs returns the module without runtime proofs. Unchanged parts
// are shared with the read-only input; neither tree may be mutated.
func EraseProofs(md ModuleData) (ModuleData, int) {
	erased := 0
	var decls []Decl
	for i := range md.Decls {
		d := &md.Decls[i]
		body := eraseTerm(d.Body, &erased)
		if body == d.Body && d.Proof == nil && d.DecreaseProof == nil {
			continue
		}
		if decls == nil {
			decls = slices.Clone(md.Decls)
		}
		if d.Proof != nil {
			erased++
		}
		if d.DecreaseProof != nil {
			erased++
		}
		decls[i].Body, decls[i].Proof, decls[i].DecreaseProof = body, nil, nil
	}
	if decls != nil {
		md.Decls = decls
	}
	md.ProofsErased += uint64(erased)
	return md, erased
}

func eraseTerm(t *Term, count *int) *Term {
	if t == nil {
		return nil
	}
	if t.Kind == KProof || t.Kind == KAssume {
		(*count)++
		return &Term{ID: t.ID, Span: t.Span, Kind: KUnit, Type: unitType()}
	}
	var args []*Term
	for i, arg := range t.Args {
		if a := eraseTerm(arg, count); a != arg {
			if args == nil {
				args = slices.Clone(t.Args)
			}
			args[i] = a
		}
	}
	var binds []*Binding
	for i, b := range t.Binds {
		if typ := eraseTerm(b.Type, count); typ != b.Type {
			if binds == nil {
				binds = slices.Clone(t.Binds)
			}
			v := *b
			v.Type = typ
			binds[i] = &v
		}
	}
	var cases []*Case
	for i, c := range t.Cases {
		if body := eraseTerm(c.Body, count); body != c.Body {
			if cases == nil {
				cases = slices.Clone(t.Cases)
			}
			v := *c
			v.Body = body
			cases[i] = &v
		}
	}
	if args == nil && binds == nil && cases == nil && t.Proof == nil {
		return t
	}
	out := *t
	out.Proof = nil
	if args != nil {
		out.Args = args
	}
	if binds != nil {
		out.Binds = binds
	}
	if cases != nil {
		out.Cases = cases
	}
	return &out
}
