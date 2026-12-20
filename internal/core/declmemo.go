package core

import (
	"encoding/binary"
	"sync"

	"hilang/internal/core/track"
	"hilang/internal/hash"
)

// Within one process the kernel admits a declaration once per content and
// environment: the pass pipeline re-admits the module after every
// rewriting pass, and most passes change a few declarations. Every global
// table an admission check reads is a track table (kenv, the function and
// handler tables, the proof environment, the byte model, the module
// constants and the proved obligations), so checking a declaration
// records exactly which entries it read. A declaration whose content is
// unchanged is admitted again without a check only while every entry it
// read has the same fingerprint in the new module (Salsa-style
// revalidation); anything else is checked again. The memo lives in this
// process only and is filled by this process's kernel, so no stored or
// transmitted answer ever stands in for a check.

// The tables of an admission check, by track identifier.
const (
	tableGlobals = iota
	tableEffects
	tableCtors
	tableProtocols
	tableDefs
	tableData
	tableCtorInfo
	tableFunctions
	tableHandlers
	tableProofDecls
	tableProofOrder
	tableProofData
	tableBoxed
	tableModelFlags
	tableConsts
	tableProved
	tableUnique
	tableNative
)

// newTable creates a table of sp, or an untracked one when sp is nil.
func newTable[V any](sp *track.Space, id int, fp func(string, V) track.Fingerprint) *track.Table[V] {
	if sp == nil {
		return track.Wrap[V](nil)
	}
	return track.New(sp, id, fp)
}

// declPrints are the content digests of a module's declarations, for the
// fingerprints of table entries derived from them. A nil *declPrints
// builds untracked tables.
type declPrints struct {
	space   *track.Space
	digests []hash.Hash
	index   map[*Decl]int
	byName  map[string][]int
}

func newDeclPrints(md ModuleData, digests []hash.Hash) *declPrints {
	p := &declPrints{space: &track.Space{}, digests: digests, index: make(map[*Decl]int, len(md.Decls)), byName: make(map[string][]int, len(md.Decls))}
	for i := range md.Decls {
		p.index[&md.Decls[i]] = i
		p.byName[md.Decls[i].Name] = append(p.byName[md.Decls[i].Name], i)
	}
	return p
}

func (p *declPrints) sp() *track.Space {
	if p == nil {
		return nil
	}
	return p.space
}

// decl fingerprints a declaration of the module by its content.
func (p *declPrints) decl(_ string, d *Decl) track.Fingerprint {
	if i, ok := p.index[d]; ok {
		return p.digests[i]
	}
	// Not one of the module's declarations: fingerprint its encoding.
	e := wireScratch.Get().(*wireEncoder)
	defer e.release()
	e.decl(d)
	return hash.BytesParts([]byte("decl\x00"), e.Encoder)
}

// named fingerprints every declaration called name, with extra.
func (p *declPrints) named(name string, extra uint64) track.Fingerprint {
	var d hash.Digest
	var n [binary.MaxVarintLen64]byte
	d.Append([]byte(name))
	d.Append(n[:binary.PutUvarint(n[:], extra)])
	for _, i := range p.byName[name] {
		d.Append(p.digests[i][:])
	}
	return d.Sum()
}

func (p *declPrints) dataInfo(_ string, info *dataInfo) track.Fingerprint {
	return p.named(info.name, uint64(info.order))
}

func (p *declPrints) ctorInfo(_ string, ci *ctorInfo) track.Fingerprint {
	if ci == nil {
		return hash.Bytes([]byte("ctor\x00nil"))
	}
	return p.named(ci.data.name, uint64(ci.data.order))
}

func (p *declPrints) roles(role string, rs []*protocolRole) track.Fingerprint {
	var d hash.Digest
	d.Append([]byte(role))
	for _, r := range rs {
		f := p.named(r.Protocol, 0)
		d.Append(f[:])
	}
	return d.Sum()
}

func encodedPrint(tag string, write func(*wireEncoder)) track.Fingerprint {
	e := wireScratch.Get().(*wireEncoder)
	defer e.release()
	e.Text(tag)
	write(e)
	return hash.Bytes(e.Encoder)
}

func termPrint(_ string, t *Term) track.Fingerprint {
	return encodedPrint("term", func(e *wireEncoder) { e.term(t) })
}

func opsPrint(_ string, ops []*Op) track.Fingerprint {
	return encodedPrint("ops", func(e *wireEncoder) {
		e.Array(len(ops))
		for _, o := range ops {
			e.signature(o.Name, o.Type, &o.Span)
		}
	})
}

func linPrint(_ string, l *LinExpr) track.Fingerprint {
	return encodedPrint("lin", func(e *wireEncoder) { e.linExpr(l) })
}

func intPrint(_ string, n int) track.Fingerprint {
	return encodedPrint("int", func(e *wireEncoder) { e.Int(int64(n)) })
}

func int64Print(_ string, n int64) track.Fingerprint {
	return encodedPrint("int", func(e *wireEncoder) { e.Int(n) })
}

func boolPrint(_ string, b bool) track.Fingerprint {
	return encodedPrint("bool", func(e *wireEncoder) { e.Bool(b) })
}

func textsPrint(_ string, ss []string) track.Fingerprint {
	return encodedPrint("texts", func(e *wireEncoder) { e.texts(ss) })
}

func obligationsPrint(_ string, os []*Obligation) track.Fingerprint {
	return encodedPrint("obligations", func(e *wireEncoder) {
		e.Array(len(os))
		for _, o := range os {
			e.obligation(o)
		}
	})
}

// admittedDecls maps a declaration's memo key to the dependencies of its
// successful checks.
var admittedDecls sync.Map // hash.Hash → *declAdmissions

// maxAdmissions bounds the environments remembered per declaration.
const maxAdmissions = 4

type declAdmissions struct {
	mu   sync.Mutex
	deps [][]track.Dep
}

// declMemoKey is the key of declaration i: its content and the module's
// source, the one input of the check that is not a table.
func (p *declPrints) declMemoKey(i int, source hash.Hash) hash.Hash {
	return hash.BytesParts([]byte("hilang-decl-admission-v1\x00"), p.digests[i][:], source[:])
}

// admitted reports whether declaration i was admitted before in an
// environment whose entries it read all have the same fingerprints now.
func (p *declPrints) admitted(i int, source hash.Hash) bool {
	v, ok := admittedDecls.Load(p.declMemoKey(i, source))
	if !ok {
		return false
	}
	a := v.(*declAdmissions)
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, deps := range a.deps {
		if p.space.Valid(deps) {
			return true
		}
	}
	return false
}

// admit records the dependencies of declaration i's successful check.
func (p *declPrints) admit(i int, source hash.Hash, deps []track.Dep) {
	v, _ := admittedDecls.LoadOrStore(p.declMemoKey(i, source), &declAdmissions{})
	a := v.(*declAdmissions)
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.deps) == maxAdmissions {
		a.deps = a.deps[1:]
	}
	a.deps = append(a.deps, deps)
}
