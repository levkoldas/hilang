package netio

import (
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the I/O lowering passes.
const DiagCode = "domain-netio"

// PolledRead is one read poll-vs-intr lowered to busy-polling.
type PolledRead struct {
	Decl string
	// Read is the operation or std::io reader lowered.
	Read string
	Span ir.Span
}

// stdReaders are the std::io functions that read a descriptor: the
// descriptor they read, as their argument index, or -1 for standard
// input.
var stdReaders = map[string]int{"std::io::readStdin": -1, "std::io::readAllStdin": -1}

// PollReads is poll-vs-intr (IMPLEMENTATION.md §13.5): the choice between
// a read that sleeps in the kernel until data arrives (the interrupt
// path, the default) and one that busy-polls. A function marked @[poll]
// trades a core for latency: each of its reads — `perform Io.read(fd, n)`,
// `perform Io.readAll(fd)` and the std::io readers of standard input —
// is preceded by `perform Io.poll(fd)`, which spins on a zero-timeout
// ppoll until the descriptor is readable, at end of file or failed, so
// the read that follows returns at once and the thread is never
// descheduled waiting for the data (Linux; other targets keep the
// blocking read). The descriptor is evaluated once, before the poll. The
// poll is an operation of Io: the rewritten functions and every function
// that calls them, directly or not, gain Io.poll in their effect rows.
// The bytes read and the traps are unchanged, so the kernel re-admits the
// rewrite.
func PollReads(v *domains.View) (*core.ModuleData, []PolledRead, error) {
	var report []PolledRead
	var out *core.ModuleData
	changed := map[string]bool{}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if !hasAttr(d, "poll") {
			continue
		}
		if d.Kind != "fn" || d.Body == nil {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[poll] applies to functions", d.Name)
		}
		fresh := 0
		var rw rewrite.Func
		rw = func(t *core.Term) (*core.Term, bool) {
			var fd *core.Term
			read := ""
			switch {
			case t.Kind == core.KPerform && (t.Name == "Io.read" && len(t.Args) == 2 || t.Name == "Io.readAll" && len(t.Args) == 1):
				fd, read = t.Args[0], t.Name
			case t.Kind == core.KApp:
				head, _ := rewrite.Head(t)
				if _, ok := stdReaders[head]; !ok {
					return nil, false
				}
				fd, read = rewrite.Int(0, t.Span), head
			default:
				return nil, false
			}
			report = append(report, PolledRead{Decl: d.Name, Read: read, Span: t.Span})
			r := *t
			r.Args = make([]*core.Term, len(t.Args))
			for k, a := range t.Args {
				r.Args[k] = rewrite.Term(a, rw)
			}
			fresh++
			if fd.Kind != core.KVar && fd.Kind != core.KLit {
				// let fd = … in Io.poll(fd); read fd …
				n := "poll$fd" + strconv.Itoa(fresh)
				value := r.Args[0]
				r.Args[0] = rewrite.Var(n, fd.Type, fd.Span)
				return wrap(n, value, poll(r.Args[0], &r, t, fresh), t), true
			}
			return poll(fd, &r, t, fresh), true
		}
		body := rewrite.Term(d.Body, rw)
		if body == d.Body {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[poll] marks a function that reads nothing", d.Name)
		}
		if out == nil {
			md := *v.Data
			md.Decls = append([]core.Decl(nil), v.Data.Decls...)
			out = &md
		}
		out.Decls[i].Body = addLabel(body, nil)
		out.Decls[i].Effect = domains.UnionRow(out.Decls[i].Effect, pollRow)
		changed[d.Name] = true
	}
	if out == nil {
		return nil, nil, nil
	}
	// The callers of the rewritten functions perform the poll too.
	for grew := true; grew; {
		grew = false
		for i := range out.Decls {
			d := &out.Decls[i]
			if changed[d.Name] || d.Body == nil {
				continue
			}
			calls := false
			rewrite.Walk(d.Body, func(t *core.Term) bool {
				calls = calls || t.Kind == core.KVar && changed[t.Name]
				return !calls
			})
			if calls {
				d.Effect = domains.UnionRow(d.Effect, pollRow)
				d.Body = addLabel(d.Body, changed)
				changed[d.Name], grew = true, true
			}
		}
	}
	return out, report, nil
}

// pollRow is the row of the poll operation.
var pollRow = core.Row{Labels: []string{"Io.poll"}}

// addLabel adds Io.poll only to subterms of t that can reach a call to a
// function in changed, preserving unrelated types, closures, and effects.
func addLabel(t *core.Term, changed map[string]bool) *core.Term {
	var reaches func(n *core.Term) bool
	reaches = func(n *core.Term) bool {
		if n == nil {
			return false
		}
		if n.Kind == core.KPerform && n.Name == "Io.poll" {
			return true
		}
		if n.Kind == core.KVar && changed[n.Name] {
			return true
		}
		if n.Kind == core.KPi || n.Kind == core.KType || n.Kind == core.KProp {
			return false
		}
		for _, a := range n.Args {
			if reaches(a) {
				return true
			}
		}
		for _, c := range n.Cases {
			if c != nil && reaches(c.Body) {
				return true
			}
		}
		return false
	}
	return rewrite.Deep(t, func(n *core.Term) *core.Term {
		if len(n.Effect.Labels) > 0 && n.Kind != core.KPerform && n.Kind != core.KPi && reaches(n) {
			n.Effect = domains.UnionRow(n.Effect, pollRow)
		}
		return n
	}, nil)
}

// poll is `perform Io.poll(fd); read` for the read t (rewritten to read).
func poll(fd, read, t *core.Term, n int) *core.Term {
	return wrap("poll$"+strconv.Itoa(n), ioPoll(fd, t.Span), read, t)
}

// wrap is `let name = value in body` with the type of t and the effects
// of both.
func wrap(name string, value, body, t *core.Term) *core.Term {
	l := rewrite.Let(name, value, body)
	l.Type, l.Effect = t.Type, domains.UnionRow(value.Effect, body.Effect)
	return l
}

func ioPoll(fd *core.Term, span ir.Span) *core.Term {
	return &core.Term{Kind: core.KPerform, Name: "Io.poll", Args: []*core.Term{fd}, Type: rewrite.Con("Unit"), Effect: pollRow, Span: span}
}

func hasAttr(d *core.Decl, name string) bool {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return true
		}
	}
	return false
}
