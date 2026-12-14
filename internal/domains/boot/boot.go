// Package boot implements the sealed-image and bootstrap passes of §24.5:
// closed-world call-graph sealing, syscall-stub erasure, unikernel linking
// into a sealed boot image with manifest, shortest verified bootstrap
// ladders and hash-chained build provenance down to the seed.
//
// The image is the module itself: its functions and call graph are read
// from CORE starting at the entry, their effects from their rows. The
// typed trace of `Boot` operations names what the image links and how
// the toolchain is bootstrapped (drivers, artifacts and rungs are
// constructors of the module's data, hashes text):
//
//	provider(label, driver)                 the driver implementing an effect label
//	driver(d, size)
//	rung(name, from, to, cost, Verified|Unverified)   bootstrap step
//	seed(artifact, hash)
//	artifact(name, rung, hash)              recorded build output
//
// Every native operation of the image (std::io's Io, and the io and par
// effects of the builtins) is a system call stub.
package boot

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

type Function struct {
	Name             string
	Callees, Effects []string
	Size             int64
}

type Rung struct {
	Name, From, To string
	Cost           int64
	Verified       bool
}

type Program struct {
	Decl      string
	Span      ir.Span
	Entry     string
	Functions map[string]Function
	Providers map[string]string
	Drivers   map[string]int64
	Stubs     map[string]string
	Rungs     []Rung
	Seed      [2]string
	Artifacts map[string][2]string // name → (rung, hash)
}

// DiagCode is the diagnostic code of the sealed-image checks.
const DiagCode = "domain-boot"

func ctorName(v domains.Value) (string, bool) {
	name := v.Name
	if i := strings.LastIndex(name, "::"); i >= 0 {
		name = name[i+2:]
	}
	return name, v.Kind == domains.VCtor && len(v.Fields) == 0
}

// syscalls maps the native effect labels to the system calls their stubs
// make.
var syscalls = map[string]string{"io": "write", "Io.write": "write", "Io.writeInt": "write", "Io.read": "read", "Io.readAll": "read",
	"par": "clone", "alloc": "mmap"}

// Extract reads the image description of each declaration performing
// Boot operations; entry is the module's entry function.
func Extract(p *domains.View, entry string) ([]Program, error) {
	var out []Program
	for _, t := range p.Traces {
		g := Program{Decl: t.Decl, Entry: entry, Span: t.Span, Functions: map[string]Function{}, Providers: map[string]string{}, Drivers: map[string]int64{},
			Stubs: map[string]string{}, Artifacts: map[string][2]string{}}
		active := false
		for _, ev := range t.Events {
			vs := ev.Values
			bad := func(shape string) error {
				return domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes %s", t.Decl, ev.Op, shape)
			}
			switch ev.Op {
			case "provider":
				d, ok := "", len(vs) == 2 && vs[0].Kind == domains.VStr
				if ok {
					d, ok = ctorName(vs[1])
				}
				if !ok {
					return nil, bad("an effect label and a driver")
				}
				g.Providers[vs[0].Str] = d
			case "driver":
				d, ok := "", len(vs) == 2 && (vs[1].Kind == domains.VInt || vs[1].Kind == domains.VNat)
				if ok {
					d, ok = ctorName(vs[0])
				}
				if !ok {
					return nil, bad("a driver and its size")
				}
				g.Drivers[d] = vs[1].Int
			case "rung":
				if len(vs) != 5 || (vs[3].Kind != domains.VInt && vs[3].Kind != domains.VNat) {
					return nil, bad("a name, two artifacts, a cost and Verified or Unverified")
				}
				var n [4]string
				for i, x := range []domains.Value{vs[0], vs[1], vs[2], vs[4]} {
					name, ok := ctorName(x)
					if !ok {
						return nil, bad("a name, two artifacts, a cost and Verified or Unverified")
					}
					n[i] = name
				}
				g.Rungs = append(g.Rungs, Rung{n[0], n[1], n[2], vs[3].Int, n[3] == "Verified"})
			case "seed":
				a, ok := "", len(vs) == 2 && vs[1].Kind == domains.VStr
				if ok {
					a, ok = ctorName(vs[0])
				}
				if !ok {
					return nil, bad("an artifact and its hash")
				}
				g.Seed = [2]string{a, vs[1].Str}
			case "artifact":
				if len(vs) != 3 || vs[2].Kind != domains.VStr {
					return nil, bad("an artifact, its rung and its hash")
				}
				a, ok1 := ctorName(vs[0])
				r, ok2 := ctorName(vs[1])
				if !ok1 || !ok2 {
					return nil, bad("an artifact, its rung and its hash")
				}
				g.Artifacts[a] = [2]string{r, vs[2].Str}
			default:
				continue
			}
			active = true
		}
		if !active {
			continue
		}
		for i := range p.Data.Decls {
			d := &p.Data.Decls[i]
			if d.Kind != "fn" || d.Body == nil {
				continue
			}
			f := Function{Name: d.Name}
			seen := map[string]bool{}
			walk(d.Body, func(x *core.Term) {
				f.Size++
				if x.Kind == core.KVar && x.Name != d.Name && !seen[x.Name] {
					if c := p.Decl(x.Name); c != nil && c.Kind == "fn" && c.Body != nil {
						seen[x.Name] = true
						f.Callees = append(f.Callees, x.Name)
					}
				}
			})
			for _, l := range d.Effect.Labels {
				if sc, ok := syscalls[l]; ok {
					f.Effects = append(f.Effects, l)
					g.Stubs[d.Name+"/"+l] = sc
				}
			}
			sort.Strings(f.Callees)
			g.Functions[d.Name] = f
		}
		out = append(out, g)
	}
	return out, nil
}

func walk(t *core.Term, f func(*core.Term)) {
	if t == nil || t.IsType() {
		return
	}
	f(t)
	for _, a := range t.Args {
		walk(a, f)
	}
	for _, c := range t.Cases {
		walk(c.Body, f)
	}
}

// Reachable returns the functions reachable from the entry.
func (g Program) Reachable() (map[string]bool, error) {
	if _, ok := g.Functions[g.Entry]; !ok {
		return nil, domains.Diagnostic(DiagCode, g.Span, "%s: entry %q is not a function", g.Decl, g.Entry)
	}
	seen := map[string]bool{g.Entry: true}
	work := []string{g.Entry}
	for len(work) > 0 {
		f := work[len(work)-1]
		work = work[:len(work)-1]
		for _, c := range g.Functions[f].Callees {
			if _, ok := g.Functions[c]; !ok {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: %s calls undefined %s", g.Decl, f, c)
			}
			if !seen[c] {
				seen[c] = true
				work = append(work, c)
			}
		}
	}
	return seen, nil
}

// Seal proves the closed world ("sealed-world-verify"): every effect
// performed by a reachable function has a provider driver that exists,
// and returns the drivers needed.
func (g Program) Seal() ([]string, error) {
	reach, err := g.Reachable()
	if err != nil {
		return nil, err
	}
	need := map[string]bool{}
	for f := range reach {
		for _, e := range g.Functions[f].Effects {
			d, ok := g.Providers[e]
			if !ok {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: the effect %s of %s has no provider in the sealed image", g.Decl, e, f)
			}
			if _, ok := g.Drivers[d]; !ok {
				return nil, domains.Diagnostic(DiagCode, g.Span, "%s: driver %s providing %s is not linked", g.Decl, d, e)
			}
			need[d] = true
		}
	}
	var ds []string
	for d := range need {
		ds = append(ds, d)
	}
	sort.Strings(ds)
	return ds, nil
}

// EraseSyscalls removes syscall stubs unreachable from the entry
// ("system-call-erase"); reachable stubs are reported as residual.
func (g Program) EraseSyscalls() ([]string, []string, error) {
	reach, err := g.Reachable()
	if err != nil {
		return nil, nil, err
	}
	var erased, kept []string
	for f, sc := range g.Stubs {
		fn, _, _ := strings.Cut(f, "/")
		if reach[fn] {
			kept = append(kept, sc)
		} else {
			erased = append(erased, sc)
		}
	}
	sort.Strings(erased)
	sort.Strings(kept)
	return erased, kept, nil
}

// Section is a placed part of the image.
type Section struct {
	Name       string
	Addr, Size int64
}

// Link lays out reachable functions (call-graph order from the entry)
// then needed drivers, each 16-byte aligned, from 0x100000 ("unikernel-
// lower").
func (g Program) Link() ([]Section, error) {
	reach, err := g.Reachable()
	if err != nil {
		return nil, err
	}
	drivers, err := g.Seal()
	if err != nil {
		return nil, err
	}
	var fs []string
	for f := range reach {
		fs = append(fs, f)
	}
	sort.Slice(fs, func(i, j int) bool {
		if (fs[i] == g.Entry) != (fs[j] == g.Entry) {
			return fs[i] == g.Entry
		}
		return fs[i] < fs[j]
	})
	addr := int64(0x100000)
	var out []Section
	place := func(name string, size int64) {
		out = append(out, Section{name, addr, size})
		addr += (size + 15) &^ 15
	}
	for _, f := range fs {
		place(f, g.Functions[f].Size)
	}
	for _, d := range drivers {
		place("driver:"+d, g.Drivers[d])
	}
	return out, nil
}

// Image emits the sealed boot image ("image-emit"): magic "HILUNIK\0",
// entry address, section count and table, then a JSON manifest; the
// image digest seals it. Parse validates the result.
func (g Program) Image() ([]byte, string, error) {
	secs, err := g.Link()
	if err != nil {
		return nil, "", err
	}
	erased, kept, err := g.EraseSyscalls()
	if err != nil {
		return nil, "", err
	}
	var b bytes.Buffer
	b.WriteString("HILUNIK\x00")
	binary.Write(&b, binary.LittleEndian, uint64(secs[0].Addr))
	binary.Write(&b, binary.LittleEndian, uint32(len(secs)))
	for _, s := range secs {
		name := make([]byte, 32)
		copy(name, s.Name)
		b.Write(name)
		binary.Write(&b, binary.LittleEndian, uint64(s.Addr))
		binary.Write(&b, binary.LittleEndian, uint64(s.Size))
	}
	manifest, err := json.Marshal(map[string]any{"entry": g.Entry, "sections": len(secs), "syscalls_erased": erased, "syscalls_residual": kept})
	if err != nil {
		return nil, "", err
	}
	binary.Write(&b, binary.LittleEndian, uint32(len(manifest)))
	b.Write(manifest)
	img := b.Bytes()
	return img, hash.Bytes(img).String(), nil
}

// ParseImage checks an image's structure.
func ParseImage(img []byte) (int, error) {
	if len(img) < 20 || string(img[:8]) != "HILUNIK\x00" {
		return 0, fmt.Errorf("boot: bad image magic")
	}
	n := int(binary.LittleEndian.Uint32(img[16:]))
	off := 20 + n*48
	if len(img) < off+4 {
		return 0, fmt.Errorf("boot: truncated section table")
	}
	var prevEnd uint64
	for i := range n {
		e := img[20+i*48:]
		addr := binary.LittleEndian.Uint64(e[32:])
		size := binary.LittleEndian.Uint64(e[40:])
		if addr < prevEnd {
			return 0, fmt.Errorf("boot: overlapping sections")
		}
		prevEnd = addr + size
	}
	m := int(binary.LittleEndian.Uint32(img[off:]))
	if len(img) != off+4+m || !json.Valid(img[off+4:]) {
		return 0, fmt.Errorf("boot: bad manifest")
	}
	return n, nil
}

// Ladder selects the cheapest bootstrap path from the seed to the target
// using only verified rungs (Dijkstra, O(E log V) with a sorted frontier
// on these sizes) ("bootstrap-ladder").
func (g Program) Ladder(target string) ([]string, int64, error) {
	dist := map[string]int64{g.Seed[0]: 0}
	via := map[string]Rung{}
	done := map[string]bool{}
	for {
		cur, best := "", int64(-1)
		for n, d := range dist {
			if !done[n] && (best < 0 || d < best || (d == best && n < cur)) {
				cur, best = n, d
			}
		}
		if cur == "" {
			break
		}
		done[cur] = true
		for _, r := range g.Rungs {
			if r.From != cur || !r.Verified {
				continue
			}
			if d, ok := dist[r.To]; !ok || best+r.Cost < d {
				dist[r.To] = best + r.Cost
				via[r.To] = r
			}
		}
	}
	if _, ok := dist[target]; !ok {
		return nil, 0, domains.Diagnostic(DiagCode, g.Span, "%s: no verified bootstrap path from %s to %s", g.Decl, g.Seed[0], target)
	}
	var path []string
	for n := target; n != g.Seed[0]; n = via[n].From {
		path = append([]string{via[n].Name}, path...)
	}
	return path, dist[target], nil
}

// Provenance verifies the build chain down to the seed ("boot-
// provenance"): each recorded artifact's hash equals H(input hash ‖ rung
// name), recursively to the seed hash, and every rung used is verified.
func (g Program) Provenance() (map[string]string, error) {
	rungs := map[string]Rung{}
	for _, r := range g.Rungs {
		rungs[r.Name] = r
	}
	memo := map[string]string{g.Seed[0]: g.Seed[1]}
	var expected func(name string, depth int) (string, error)
	expected = func(name string, depth int) (string, error) {
		if h, ok := memo[name]; ok {
			return h, nil
		}
		if depth > len(g.Artifacts)+1 {
			return "", domains.Diagnostic(DiagCode, g.Span, "%s: provenance of %s is cyclic", g.Decl, name)
		}
		a, ok := g.Artifacts[name]
		if !ok {
			return "", domains.Diagnostic(DiagCode, g.Span, "%s: %s has no recorded build", g.Decl, name)
		}
		r, ok := rungs[a[0]]
		if !ok || r.To != name || !r.Verified {
			return "", domains.Diagnostic(DiagCode, g.Span, "%s: %s was built by unverified or unknown rung %s", g.Decl, name, a[0])
		}
		in, err := expected(r.From, depth+1)
		if err != nil {
			return "", err
		}
		h := hash.Bytes([]byte(in + "\x00" + r.Name)).String()
		memo[name] = h
		return h, nil
	}
	out := map[string]string{}
	for name, a := range g.Artifacts {
		h, err := expected(name, 0)
		if err != nil {
			return nil, err
		}
		if h != a[1] {
			return nil, domains.Diagnostic(DiagCode, g.Span, "%s: %s recorded hash %s, chain gives %s", g.Decl, name, a[1], h)
		}
		out[name] = h
	}
	return out, nil
}
