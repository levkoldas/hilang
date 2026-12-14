// Package cert defines proof certificates and translation-validation chains.
package cert

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/bv"
	"hilang/internal/hash"
	"hilang/internal/query"
	"hilang/internal/vg"
)

// Certificate is the kernel-admitted proof record for one obligation.
type Certificate struct {
	Version   uint64
	Source    hash.Hash
	Goal      hash.Hash
	Solver    string
	Proof     []byte
	Checker   string
	EnvDigest hash.Hash
}

// Verify checks that a certificate is structurally complete and matches its goal.
func (c Certificate) Verify(goal hash.Hash) error {
	if c.Version != 1 {
		return errors.New("unsupported certificate version")
	}
	if c.Solver == "" || c.Checker == "" {
		return errors.New("certificate missing solver or checker")
	}
	if c.Goal != goal {
		return errors.New("certificate goal mismatch")
	}
	if len(c.Proof) == 0 {
		return errors.New("empty proof payload")
	}
	return nil
}

// Claim is one equivalence or refinement step in a ReflCert.
type Claim struct {
	Relation string
	Before   hash.Hash
	After    hash.Hash
	Solver   hash.Hash
	// Proof is the content address of the claim's proof payload, zero
	// when the relation has none.
	Proof hash.Hash
}

// ReflCert records the claims that justify one pass's changes. Its
// address (Hash) identifies it; its validity is the re-check of every claim
// (Verify), never a digest of itself.
type ReflCert struct {
	Version            uint64
	Function           hash.Hash
	Pass               string
	BeforeIR           hash.Hash
	AfterIR            hash.Hash
	Precondition       hash.Hash
	Claims             []Claim
	SolverCertificates []hash.Hash
}

// ClaimChecker re-checks an external claim payload against its claimed before
// and after IR/artifact digests.
type ClaimChecker func(before, after hash.Hash, payload []byte) error

type proofKey struct {
	relation string
	before   hash.Hash
	after    hash.Hash
	digest   hash.Hash
}

// checkedPayloads remembers the payloads already re-checked in this
// process, by content address and claimed before/after hashes.
var checkedPayloads sync.Map // proofKey -> struct{}

type proofSource struct {
	read     func(hash.Hash) ([]byte, bool)
	store    *query.Store
	uncached bool
}

func (s proofSource) lookup(k proofKey) (payload []byte, present, checked bool, err error) {
	if !s.uncached {
		_, checked = checkedPayloads.Load(k)
		if !checked {
			if checked, err = checkedBefore(k); err != nil {
				return nil, false, false, err
			}
			if checked {
				checkedPayloads.Store(k, struct{}{})
			}
		}
	}
	if s.store != nil {
		// The Store admits only owned, digest-checked bytes. Once the
		// checker has seen the proof, we still require its presence in
		// this store but needn't retrieve another mutable copy.
		if checked {
			return nil, s.store.Has(k.digest), true, nil
		}
		payload, present = s.store.Get(k.digest)
		return payload, present, false, nil
	}
	payload, present = s.read(k.digest)
	if !present || hash.Bytes(payload) != k.digest {
		return nil, false, false, nil
	}
	return payload, true, checked, nil
}

// Verify checks the structure of a ReflCert and re-checks every claim: a
// fold claim is re-evaluated, bdd and ring claims are re-proved from their
// payload (two length-prefixed bv encodings), a magic-division claim
// re-checks the Granlund–Montgomery hypothesis of its triple and that its
// quotient is the emitted template, a tensor-rule claim must name a known
// tensor rule, value-graph claims replay their proof, and a checked claim
// must leave its function unchanged. The pipeline relations of a
// compilation's chain (PipelineRelations) stand for entries whose own
// certificates the chain's verifier re-checks. Any other relation is
// rejected (ErrNotProof). load fetches a payload by
// content address; external checks the payloads of relations only another
// package can re-check (the backend's "equations", "ranges" and "decoded").
func (r ReflCert) Verify(load func(hash.Hash) ([]byte, bool), external map[string]ClaimChecker) error {
	if err := r.checkHeader(); err != nil {
		return err
	}
	return r.checkClaims(proofSource{read: load}, external)
}

// VerifyUncached re-checks every claim from scratch without consulting or
// trusting any in-memory or on-disk claim cache (used by himanifest verify).
func (r ReflCert) VerifyUncached(load func(hash.Hash) ([]byte, bool), external map[string]ClaimChecker) error {
	if err := r.checkHeader(); err != nil {
		return err
	}
	return r.checkClaims(proofSource{read: load, uncached: true}, external)
}

// Seal verifies the claims of a newly issued certificate and returns its
// address.
func (r *ReflCert) Seal(load func(hash.Hash) ([]byte, bool), external map[string]ClaimChecker) (hash.Hash, error) {
	return r.seal(proofSource{read: load}, external)
}

// SealStored is Seal for proofs in a content-addressed store. It uses the
// store's digest checks rather than rehashing bytes read from it.
func (r *ReflCert) SealStored(store *query.Store, external map[string]ClaimChecker) (hash.Hash, error) {
	return r.seal(proofSource{store: store}, external)
}

func (r *ReflCert) seal(source proofSource, external map[string]ClaimChecker) (hash.Hash, error) {
	if err := r.checkHeader(); err != nil {
		return hash.Hash{}, err
	}
	if err := r.checkClaims(source, external); err != nil {
		return hash.Hash{}, err
	}
	return r.Hash(), nil
}

func (r *ReflCert) checkHeader() error {
	if r.Version != 1 || r.Pass == "" {
		return errors.New("invalid ReflCert header")
	}
	return nil
}

func (r *ReflCert) checkClaims(source proofSource, external map[string]ClaimChecker) error {
	for i := range r.Claims {
		c := &r.Claims[i]
		if c.Relation == "" {
			return errors.New("unnamed ReflCert claim")
		}
		check, isExternal := external[c.Relation]
		switch {
		case isExternal || checkedRelations[c.Relation]:
		case c.Relation == RelChecked:
			if c.Before != c.After {
				return fmt.Errorf("claim %d (checked): a check changed its function", i)
			}
			continue
		case PipelineRelations[c.Relation]:
			continue
		default:
			return fmt.Errorf("claim %d (%s): %w", i, c.Relation, ErrNotProof)
		}
		key := proofKey{c.Relation, c.Before, c.After, c.Proof}
		payload, present, checked, err := source.lookup(key)
		if err != nil {
			return fmt.Errorf("claim %d (%s): %w", i, c.Relation, err)
		}
		if !present {
			return fmt.Errorf("claim %d (%s): proof payload %s missing", i, c.Relation, c.Proof)
		}
		if checked {
			continue
		}
		if !isExternal {
			check = func(_, _ hash.Hash, p []byte) error { return checkClaim(c.Relation, p) }
		}
		if err := check(c.Before, c.After, payload); err != nil {
			return fmt.Errorf("claim %d (%s): %w", i, c.Relation, err)
		}
		if !source.uncached {
			if err := noteChecked(key); err != nil {
				return fmt.Errorf("claim %d (%s): %w", i, c.Relation, err)
			}
		}
	}
	return nil
}

// ErrNotProof rejects a claim whose relation is not a proof.
var ErrNotProof = errors.New("not a proof: the change is neither proved nor refused")

// RelChecked is the relation of a check stage's record: the function is
// unchanged.
const RelChecked = "checked"

// PipelineRelations are the relations of a compilation chain's entries
// (manifest.PipelineCertificate): each stands for an entry certificate the
// chain verifier re-checks on its own.
var PipelineRelations = map[string]bool{"identity": true, "kernel-readmitted": true, "proof-erased": true, "backend": true, "validates": true}

// checkedRelations are the relations whose payloads Verify re-checks.
var checkedRelations = map[string]bool{"bdd": true, "ring": true, "magic-division": true, "tensor-rule": true, "fold": true, "value-graph": true,
	"machine-value-graph": true}

// tensorRules are the tensor e-graph rules of the backend, each an
// identity of the matrix ring over Z/2^64 (T is transposition, k a scalar).
var tensorRules = map[string]bool{
	"T(Ta)=a": true, "T(a±b)=Ta±Tb": true, "T(ka)=kTa": true, "T(ab)=TbTa": true,
	"(ab)c=a(bc)": true, "ab+ac=a(b+c)": true, "ac+bc=(a+b)c": true,
	"k(ab)=(ka)b=a(kb)": true, "k(a+b)=ka+kb": true, "a+b=b+a": true,
}

func checkClaim(relation string, payload []byte) error {
	switch relation {
	case "fold":
		return checkFold(string(payload))
	case "value-graph", "machine-value-graph":
		return vg.VerifyProof(payload, 1<<16)
	case "tensor-rule":
		if !tensorRules[string(payload)] {
			return fmt.Errorf("unknown tensor rule %q", payload)
		}
		return nil
	case "magic-division":
		if len(payload) == 0 || payload[0] > 1 {
			return errors.New("bad magic-division kind")
		}
		mod := payload[0] == 1
		payload = payload[1:]
		var triple [3]int64
		for k := range triple {
			v, n := binary.Varint(payload)
			if n <= 0 {
				return errors.New("truncated magic triple")
			}
			triple[k], payload = v, payload[n:]
		}
		if triple[2] < 0 || !bv.MagicValid(triple[0], triple[1], uint64(triple[2])) {
			return errors.New("magic-division hypothesis fails")
		}
		rhs, err := payloadExprs(payload, 1)
		if err != nil {
			return err
		}
		if !bv.DivisionMatches(mod, triple[0], triple[1], uint64(triple[2]), rhs[0], bv.ClaimLimit) {
			return errors.New("quotient is not the magic-division template")
		}
		return nil
	}
	sides, err := payloadExprs(payload, 2)
	if err != nil {
		return err
	}
	if relation == "ring" {
		if !bv.RingEqual(sides[0], sides[1]) {
			return errors.New("sides not equal in ring normal form")
		}
		return nil
	}
	if !bv.ProveEqual(sides[0], sides[1], bv.ClaimLimit) {
		return errors.New("sides not proved equal")
	}
	return nil
}

// payloadExprs decodes exactly n length-prefixed bv encodings.
func payloadExprs(payload []byte, n int) ([]*bv.Expr, error) {
	out := make([]*bv.Expr, n)
	for k := range out {
		l, w := binary.Uvarint(payload)
		if w <= 0 || l > uint64(len(payload)-w) {
			return nil, errors.New("truncated payload")
		}
		e, err := bv.Decode(payload[w : w+int(l)])
		if err != nil {
			return nil, err
		}
		out[k], payload = e, payload[w+int(l):]
	}
	if len(payload) != 0 {
		return nil, errors.New("trailing bytes in payload")
	}
	return out, nil
}

// checkFold re-evaluates a fold claim "<op> <a> <b> <result>".
func checkFold(text string) error {
	f := strings.Fields(text)
	if len(f) != 4 {
		return fmt.Errorf("bad fold claim %q", text)
	}
	var v [3]uint64
	for i, s := range f[1:] {
		n, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			return fmt.Errorf("bad fold claim %q: %w", text, err)
		}
		v[i] = n
	}
	got, ok := bv.EvalOp(f[0], v[0], v[1])
	if !ok || got != v[2] {
		return fmt.Errorf("fold claim %q does not evaluate", text)
	}
	return nil
}
