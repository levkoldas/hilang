package netio

import (
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// Gather is one write of a concatenation lowered to a gather of its
// parts.
type Gather struct {
	Decl  string
	Parts int
	Span  ir.Span
}

// stdWriter is a std::io function that writes its String argument
// (after the type and instance arguments) to a descriptor, then a
// newline when nl is set.
type stdWriter struct {
	fd int64
	nl bool
}

var stdWriters = map[string]stdWriter{
	"std::io::print": {1, false}, "std::io::println": {1, true},
	"std::io::eprint": {2, false}, "std::io::eprintln": {2, true},
}

// ioWrite finds the newline write `perform Io.write(fd, "\n")` of the
// module's std::io writers: the lowered writes are copies of it
// (operation, type and effect row as the elaborator wrote them).
func ioWrite(v *domains.View) *core.Term {
	var found *core.Term
	for name := range stdWriters {
		d := v.Decl(name)
		if d == nil {
			continue
		}
		rewrite.Walk(d.Body, func(t *core.Term) bool {
			if found == nil && t.Kind == core.KPerform && t.Name == "Io.write" && len(t.Args) == 2 && t.Args[1].Kind == core.KLit && t.Args[1].Text == "\n" {
				found = t
			}
			return found == nil
		})
		if found != nil {
			break
		}
	}
	return found
}

// ZeroCopy lowers writes of buffers built by concatenation to a gather of
// the parts ("zero-copy-lower"): `perform Io.write(fd, a ++ b)` becomes a
// write of a and a write of b from their own memory, and print/println
// (and the stderr variants) of a String concatenation likewise; nested
// concatenations become one write per leaf. The concatenated buffer is
// never built: no arena block, no copy of a and b into it (the bounce
// buffer of the logical write). Every part is evaluated first, in source
// order (let-bound), so the bytes written and any trap or effect of
// evaluating the parts happen as before; the descriptor receives the
// same bytes in the same order. The std::io writers become writes of
// their parts through Io (their String instance writes with Io.write),
// then the newline.
func ZeroCopy(v *domains.View) (*core.ModuleData, []Gather, error) {
	var gathers []Gather
	template := ioWrite(v)
	fresh := 0
	name := func() string {
		fresh++
		return "zc$" + strconv.Itoa(fresh)
	}
	out, n := rewrite.Module(v.Data, func(d *core.Decl) rewrite.Func {
		var rw rewrite.Func
		rw = func(t *core.Term) (*core.Term, bool) {
			// The part to write and how to write one part.
			var payload *core.Term
			var write func(part *core.Term, last bool) *core.Term
			switch {
			case t.Kind == core.KPerform && t.Name == "Io.write" && len(t.Args) == 2:
				payload = t.Args[1]
				fd := t.Args[0]
				write = func(part *core.Term, last bool) *core.Term {
					w := *t
					w.Args = []*core.Term{fd, part}
					return &w
				}
				if !isConcat(payload) {
					return nil, false
				}
				// The descriptor is evaluated before the payload.
				if fd.Kind != core.KVar && fd.Kind != core.KLit {
					n := name()
					fdv := rewrite.Var(n, fd.Type, fd.Span)
					inner := *t
					inner.Args = []*core.Term{fdv, payload}
					body, _ := rw(&inner)
					return rewrite.Let(n, rewrite.Term(fd, rw), body), true
				}
			case t.Kind == core.KApp && template != nil:
				head, args := rewrite.Head(t)
				w, ok := stdWriters[head]
				if !ok || len(args) != 3 || !isConcat(args[2]) || !isString(args[0]) {
					return nil, false
				}
				payload = args[2]
				perform := func(fd int64, part *core.Term) *core.Term {
					p := *template
					p.Args = []*core.Term{rewrite.Int(fd, t.Span), part}
					p.Span = t.Span
					return &p
				}
				write = func(part *core.Term, last bool) *core.Term {
					if !last || !w.nl {
						return perform(w.fd, part)
					}
					nl := *template.Args[1]
					nl.Span = t.Span
					return rewrite.Let(name(), perform(w.fd, part), perform(w.fd, &nl))
				}
			default:
				return nil, false
			}
			parts := leaves(payload, nil)
			names := make([]string, len(parts))
			for i, p := range parts {
				parts[i] = rewrite.Term(p, rw)
				names[i] = name()
			}
			// let p₁ = … in … let pₖ = … in write p₁; …; write pₖ
			body := write(rewrite.Var(names[len(parts)-1], parts[len(parts)-1].Type, t.Span), true)
			for i := len(parts) - 2; i >= 0; i-- {
				body = rewrite.Let(name(), write(rewrite.Var(names[i], parts[i].Type, t.Span), false), body)
			}
			for i := len(parts) - 1; i >= 0; i-- {
				body = rewrite.Let(names[i], parts[i], body)
			}
			body.Type = t.Type
			gathers = append(gathers, Gather{Decl: d.Name, Parts: len(parts), Span: t.Span})
			return body, true
		}
		return rw
	})
	if n == 0 {
		return nil, nil, nil
	}
	return &out, gathers, nil
}

// isConcat reports whether t is a string concatenation.
func isConcat(t *core.Term) bool {
	head, args := rewrite.Head(t)
	return head == "string_concat" && t.Kind == core.KApp && len(args) == 2
}

// leaves flattens nested concatenations into their parts, left to right.
func leaves(t *core.Term, out []*core.Term) []*core.Term {
	if isConcat(t) {
		return leaves(t.Args[2], leaves(t.Args[1], out))
	}
	return append(out, t)
}

func isString(t *core.Term) bool {
	return t != nil && t.Kind == core.KCon && t.Name == "String"
}
