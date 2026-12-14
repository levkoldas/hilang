package core

import (
	"hilang/internal/cbor"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Seal hashes a module's interface: every declaration's kind, name,
// modifiers, parameter types and multiplicities, result type, effect row,
// grade and contracts; effect operations, constructors and protocol
// fields; and for theorems, lemmas and laws their statements and proof
// certificates. Function bodies are not part of the interface, so
// implementation changes that keep every signature, contract, law and
// proof leave the seal unchanged and dependents need no re-check.
func Seal(m ir.Module) (hash.Hash, error) {
	md, err := Decode(m)
	if err != nil {
		return hash.Hash{}, err
	}
	return md.InterfaceSeal(), nil
}

// InterfaceSeal returns the interface hash of an already decoded module.
func (md ModuleData) InterfaceSeal() hash.Hash {
	e := wireEncoder{Encoder: make(cbor.Encoder, 0, 256)}
	e.Array(len(md.Decls))
	for i := range md.Decls {
		d := &md.Decls[i]
		fields := 10
		if d.Proof != nil {
			fields++
		}
		e.Map(fields)
		e.Text("kind")
		e.Text(d.Kind)
		e.Text("name")
		e.Text(d.Name)
		e.Text("grade")
		e.Text(d.Grade.String())
		if d.Proof != nil {
			e.Text("proof")
			e.Array(proofNodeCount(d.Proof))
			appendProofSeal(&e.Encoder, d.Proof)
		}
		e.Text("effect")
		e.Text(d.Effect.String())
		e.Text("params")
		e.Array(len(d.Params))
		for _, b := range d.Params {
			e.Array(3)
			e.Text(b.Name)
			e.Text(multString(b.Mult))
			sealType(&e.Encoder, b.Type)
		}
		e.Text("result")
		sealType(&e.Encoder, d.Result)
		e.Text("members")
		e.Array(len(d.Ops) + len(d.Ctors) + len(d.Fields))
		for _, op := range d.Ops {
			sealMember(&e.Encoder, "op", op.Name, op.Type)
		}
		for _, c := range d.Ctors {
			sealMember(&e.Encoder, "ctor", c.Name, c.Type)
		}
		for _, f := range d.Fields {
			sealMember(&e.Encoder, "field", f.Name, f.Type)
		}
		e.Text("contracts")
		e.Array(len(d.Contracts))
		for _, c := range d.Contracts {
			e.Array(2)
			e.Text(c.Kind)
			e.Text(c.Text)
		}
		e.Text("modifiers")
		e.texts(d.Modifiers)
		e.Text("attributes")
		e.texts(d.Attributes)
	}
	return hash.Bytes(e.Encoder)
}

func sealType(e *cbor.Encoder, t *Term) {
	if t == nil {
		e.Text("")
	} else {
		e.Text(t.String())
	}
}

func sealMember(e *cbor.Encoder, kind, name string, typ *Term) {
	e.Array(3)
	e.Text(kind)
	e.Text(name)
	sealType(e, typ)
}

func proofNodeCount(p *Proof) int {
	if p == nil {
		return 0
	}
	n := 1
	for _, arg := range p.Args {
		n += proofNodeCount(arg)
	}
	return n
}

// appendProofSeal writes the proof's goals and certificate hashes in preorder.
func appendProofSeal(e *cbor.Encoder, p *Proof) {
	if p == nil {
		return
	}
	var digest hash.Hash
	if p.Cert != nil {
		digest = p.Cert.Hash()
	}
	e.Array(3)
	e.Text(p.Kind.String())
	e.Text(p.Goal)
	e.ByteString(digest[:])
	for _, arg := range p.Args {
		appendProofSeal(e, arg)
	}
}
