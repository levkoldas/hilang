package cert

import (
	"hilang/internal/cbor"
	"hilang/internal/hash"
)

const digestHeader = "\x58\x20" // CBOR byte string of 32 bytes
const wireHashSize = len(digestHeader) + len(hash.Hash{})

func headSize(n uint64) int {
	switch {
	case n < 24:
		return 1
	case n < 1<<8:
		return 2
	case n < 1<<16:
		return 3
	default:
		return 5 // the existing wire format uses a four-byte length
	}
}

func uintSize(n uint64) int {
	if n < 1<<32 {
		return headSize(n)
	}
	return 9
}

func stringSize(n int) int { return headSize(uint64(n)) + n }

// CBORSize returns the number of bytes AppendCBOR will write.
func (c *Certificate) CBORSize() int {
	const fixed = 1 + 7 + len("CheckerEnvDigestGoalProofSolverSourceVersion") + 3*wireHashSize
	return fixed + stringSize(len(c.Checker)) + stringSize(len(c.Proof)) + stringSize(len(c.Solver)) + uintSize(c.Version)
}

// AppendCBOR writes the certificate in the historical struct field order
// (lexical by name, not the encoded-key order used for ordinary maps).
func (c *Certificate) AppendCBOR(e *cbor.Encoder) {
	c.appendProofHeader(e)
	*e = append(*e, c.Proof...)
	c.appendProofSuffix(e)
}

func (c *Certificate) appendProofHeader(e *cbor.Encoder) {
	e.Map(7)
	e.Text("Checker")
	e.Text(c.Checker)
	e.Text("EnvDigest")
	e.ByteString(c.EnvDigest[:])
	e.Text("Goal")
	e.ByteString(c.Goal[:])
	e.Text("Proof")
	*e = cbor.AppendByteStringHeader(*e, len(c.Proof))
}

func (c *Certificate) appendProofSuffix(e *cbor.Encoder) {
	e.Text("Solver")
	e.Text(c.Solver)
	e.Text("Source")
	e.ByteString(c.Source[:])
	e.Text("Version")
	e.Uint(c.Version)
}

// Hash returns the content address of the certificate.
func (c Certificate) Hash() hash.Hash {
	n := c.CBORSize()
	if n <= 1024 {
		e := cbor.BorrowEncoder(n)
		c.AppendCBOR(e)
		h := hash.Bytes(*e)
		cbor.ReleaseEncoder(e)
		return h
	}
	// Hash the proof in place and encode only the surrounding fields.
	e := cbor.BorrowEncoder(n - len(c.Proof))
	split := c.AppendProofFraming(e)
	h := hash.BytesParts((*e)[:split], c.Proof, (*e)[split:])
	cbor.ReleaseEncoder(e)
	return h
}

// AppendProofFraming appends a certificate's CBOR except for the proof
// bytes themselves. The returned offset is where those bytes belong.
func (c *Certificate) AppendProofFraming(e *cbor.Encoder) int {
	c.appendProofHeader(e)
	at := len(*e)
	c.appendProofSuffix(e)
	return at
}

// Hash returns the content address of the certificate.
func (r ReflCert) Hash() hash.Hash {
	e := r.encode()
	h := hash.Bytes(*e)
	cbor.ReleaseEncoder(e)
	return h
}

func (r *ReflCert) encode() *cbor.Encoder {
	// Fixed CBOR field framing, in struct field order.
	const (
		afterIR        = "\xa8\x67AfterIR" + digestHeader
		beforeIR       = "\x68BeforeIR" + digestHeader
		claimsKey      = "\x66Claims"
		claimAfter     = "\xa5\x65After" + digestHeader
		claimBefore    = "\x66Before" + digestHeader
		claimProof     = "\x65Proof" + digestHeader
		claimRelation  = "\x68Relation"
		claimSolver    = "\x66Solver" + digestHeader
		functionKey    = "\x68Function" + digestHeader
		passKey        = "\x64Pass"
		preKey         = "\x6cPrecondition" + digestHeader
		solverCertsKey = "\x72SolverCertificates"
		versionKey     = "\x67Version"

		fixed      = len(afterIR+beforeIR+claimsKey+functionKey+passKey+preKey+solverCertsKey+versionKey) + 4*len(hash.Hash{})
		claimFixed = len(claimAfter+claimBefore+claimProof+claimRelation+claimSolver) + 4*len(hash.Hash{})
	)
	n := fixed + stringSize(len(r.Pass)) + uintSize(r.Version) +
		headSize(uint64(len(r.Claims))) + len(r.Claims)*claimFixed +
		headSize(uint64(len(r.SolverCertificates))) + len(r.SolverCertificates)*wireHashSize
	for i := range r.Claims {
		n += stringSize(len(r.Claims[i].Relation))
	}
	e := cbor.BorrowEncoder(n)
	wire := append(*e, afterIR...)
	wire = append(wire, r.AfterIR[:]...)
	wire = append(wire, beforeIR...)
	wire = append(wire, r.BeforeIR[:]...)
	wire = append(wire, claimsKey...)
	wire.Array(len(r.Claims))
	for i := range r.Claims {
		c := &r.Claims[i]
		wire = append(wire, claimAfter...)
		wire = append(wire, c.After[:]...)
		wire = append(wire, claimBefore...)
		wire = append(wire, c.Before[:]...)
		wire = append(wire, claimProof...)
		wire = append(wire, c.Proof[:]...)
		wire = append(wire, claimRelation...)
		wire.Text(c.Relation)
		wire = append(wire, claimSolver...)
		wire = append(wire, c.Solver[:]...)
	}
	wire = append(wire, functionKey...)
	wire = append(wire, r.Function[:]...)
	wire = append(wire, passKey...)
	wire.Text(r.Pass)
	wire = append(wire, preKey...)
	wire = append(wire, r.Precondition[:]...)
	wire = append(wire, solverCertsKey...)
	wire.Array(len(r.SolverCertificates))
	for i := range r.SolverCertificates {
		wire = append(wire, digestHeader...)
		wire = append(wire, r.SolverCertificates[i][:]...)
	}
	wire = append(wire, versionKey...)
	wire.Uint(r.Version)
	*e = wire
	return e
}
