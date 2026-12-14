// Package manifest is the artifact manifest every HILANG compilation embeds
// (the ELF note .note.hilang.manifest, the Wasm custom section hilang.manifest)
// and its independent verifier.
//
// The manifest is one canonical CBOR map (RFC 8949 §4.2.1). The compiler
// fills it; the keys below are the ones the verifier re-checks, and the
// Validation record carries everything needed to re-check the compilation's
// certificates without the compiler: the certificate chain with every proof,
// the sealed backend validation certificates with their proof payloads, and
// the elaborated CORE module for a kernel replay.
package manifest

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"

	"hilang/internal/cbor"
	"hilang/internal/cert"
	"hilang/internal/hash"
)

// Manifest keys the verifier reads.
const (
	KeyVersion               = "version"
	KeySource                = "source"
	KeyCore                  = "core"
	KeyFinal                 = "final"
	KeyTarget                = "target"
	KeyCertificateChain      = "certificate_chain"
	KeyTranslationValidation = "translation_validation"
	KeyValidation            = "validation"
)

// Version is the manifest schema version.
const Version = 1

// ELF and Wasm containers of the manifest.
const (
	ELFSection  = ".note.hilang.manifest"
	ELFNoteName = "hilang"
	ELFNoteType = 1
	WasmSection = "hilang.manifest"
)

// Entry is the record of one pass of the compilation. Status is what the
// pass did (pass.Status: transformed, checked, domain, declined, unverified)
// and Reason why it declined or is unverified. A certified entry's Relation
// is the checked relation between Before and After — "identity",
// "kernel-readmitted", "backend" (re-checked validation claims), or
// "validates" for the strategy certificate — and Artifact the address of
// what the pass established (for "backend", its validation certificate).
// Declined and unverified entries carry no certificate.
type Entry struct {
	Pass        string
	Status      string
	Reason      string
	Relation    string
	Before      hash.Hash
	After       hash.Hash
	Artifact    hash.Hash
	Hash        hash.Hash
	Certificate cert.Certificate
}

// Certified reports whether the entry carries a certificate.
func (e *Entry) Certified() bool { return e.Relation != "" }

// Validation is the proof material of one compilation.
type Validation struct {
	// Start is the content address of the module the first pass
	// consumed: Core.
	Start hash.Hash
	// Entries is the certificate chain in pipeline order: registry
	// passes, then the strategy certificate, then backend passes.
	Entries []Entry
	// Backend holds the sealed validation certificate of each "backend"
	// entry, in entry order.
	Backend []cert.ReflCert
	// Payloads are the proof payloads the Backend claims address.
	Payloads [][]byte
	// Modules are the outputs of the "kernel-readmitted" entries, which
	// the verifier re-admits with the kernel.
	Modules [][]byte
	// Core is the elaborated CORE module's data, whose content address is
	// the manifest's core hash.
	Core []byte
}

// ChainDigest is the content address of a certificate chain: the digest of
// its canonical struct-order CBOR encoding. It checks while hashing that
// every entry's Hash addresses its certificate, so no proof is hashed twice.
func ChainDigest(entries []Entry) (hash.Hash, error) {
	var d hash.Digest
	dst := cbor.BorrowEncoder(512)
	defer cbor.ReleaseEncoder(dst)
	dst.Array(len(entries))
	d.Append(*dst)
	for i := range entries {
		if !entries[i].hashInto(&d, dst) {
			return hash.Hash{}, fmt.Errorf("manifest: certificate digest mismatch for %s", entries[i].Pass)
		}
	}
	return d.Sum(), nil
}

// hashInto streams the entry in struct field order (lexical by name).
// Only its framing is encoded into dst; the proof bytes are read in place.
func (e *Entry) hashInto(d *hash.Digest, dst *cbor.Encoder) bool {
	*dst = (*dst)[:0]
	dst.Map(9)
	dst.Text("After")
	dst.ByteString(e.After[:])
	dst.Text("Artifact")
	dst.ByteString(e.Artifact[:])
	dst.Text("Before")
	dst.ByteString(e.Before[:])
	dst.Text("Certificate")
	start := len(*dst)
	at := e.Certificate.AppendProofFraming(dst)
	end := len(*dst)
	if e.Hash != hash.BytesParts((*dst)[start:at], e.Certificate.Proof, (*dst)[at:end]) {
		return false
	}
	dst.Text("Hash")
	dst.ByteString(e.Hash[:])
	dst.Text("Pass")
	dst.Text(e.Pass)
	dst.Text("Reason")
	dst.Text(e.Reason)
	dst.Text("Relation")
	dst.Text(e.Relation)
	dst.Text("Status")
	dst.Text(e.Status)
	d.Append((*dst)[:at])
	d.Append(e.Certificate.Proof)
	d.Append((*dst)[at:])
	return true
}

// PipelineCertificate is the unsealed translation-validation certificate
// of a compilation: one claim per certified chain entry, bound to the source
// and the chain digest. Its sealed address is the manifest's
// translation_validation.
func PipelineCertificate(source, start, end, chain hash.Hash, entries []Entry) cert.ReflCert {
	var claims []cert.Claim
	var solverCerts []hash.Hash
	for i := range entries {
		e := &entries[i]
		if !e.Certified() {
			continue
		}
		claims = append(claims, cert.Claim{Relation: e.Relation, Before: e.Before, After: e.After, Solver: e.Hash})
		solverCerts = append(solverCerts, e.Hash)
	}
	return cert.ReflCert{
		Version:            1,
		Function:           source,
		Pass:               "pipeline",
		BeforeIR:           start,
		AfterIR:            end,
		Precondition:       hash.From(map[string]any{"source": source, "chain": chain}),
		Claims:             claims,
		SolverCertificates: solverCerts,
	}
}

// Extract returns the manifest bytes embedded in an ELF file or a Wasm
// module, and for ELF the GNU build-id (nil when absent), which is the
// manifest's content address.
func Extract(artifact []byte) (raw, buildID []byte, err error) {
	switch {
	case bytes.HasPrefix(artifact, []byte(elf.ELFMAG)):
		return extractELF(artifact)
	case bytes.HasPrefix(artifact, []byte("\x00asm")):
		raw, err := extractWasm(artifact)
		return raw, nil, err
	}
	return nil, nil, errors.New("manifest: artifact is neither ELF nor Wasm")
}

func extractELF(artifact []byte) (raw, buildID []byte, err error) {
	f, err := elf.NewFile(bytes.NewReader(artifact))
	if err != nil {
		return nil, nil, fmt.Errorf("manifest: %w", err)
	}
	section := f.Section(ELFSection)
	if section == nil {
		return nil, nil, fmt.Errorf("manifest: no %s section", ELFSection)
	}
	data, err := section.Data()
	if err != nil {
		return nil, nil, fmt.Errorf("manifest: %s: %w", ELFSection, err)
	}
	name, typ, raw, err := parseNote(data, f.ByteOrder)
	if err != nil {
		return nil, nil, err
	}
	if name != ELFNoteName || typ != ELFNoteType {
		return nil, nil, fmt.Errorf("manifest: %s holds note %q type %d", ELFSection, name, typ)
	}
	if s := f.Section(".note.gnu.build-id"); s != nil {
		data, err := s.Data()
		if err != nil {
			return nil, nil, fmt.Errorf("manifest: build-id: %w", err)
		}
		name, typ, desc, err := parseNote(data, f.ByteOrder)
		if err != nil {
			return nil, nil, err
		}
		if name != "GNU" || typ != 3 {
			return nil, nil, fmt.Errorf("manifest: build-id section holds note %q type %d", name, typ)
		}
		buildID = desc
	}
	return raw, buildID, nil
}

// parseNote decodes the single ELF note in data.
func parseNote(data []byte, order binary.ByteOrder) (name string, typ uint32, desc []byte, err error) {
	if len(data) < 12 {
		return "", 0, nil, errors.New("manifest: truncated ELF note")
	}
	namesz, descsz := uint64(order.Uint32(data[0:])), uint64(order.Uint32(data[4:]))
	typ = order.Uint32(data[8:])
	descAt := 12 + (namesz+3)&^3
	if namesz == 0 || descAt > uint64(len(data)) || descsz > uint64(len(data))-descAt {
		return "", 0, nil, errors.New("manifest: ELF note overruns its section")
	}
	nameBytes := data[12 : 12+namesz]
	if nameBytes[namesz-1] != 0 {
		return "", 0, nil, errors.New("manifest: ELF note name is not terminated")
	}
	return string(nameBytes[:namesz-1]), typ, data[descAt : descAt+descsz], nil
}

func extractWasm(module []byte) ([]byte, error) {
	if len(module) < 8 {
		return nil, errors.New("manifest: truncated Wasm module")
	}
	rest := module[8:]
	for len(rest) > 0 {
		id := rest[0]
		size, n := binary.Uvarint(rest[1:])
		if n <= 0 || size > uint64(len(rest)-1-n) {
			return nil, errors.New("manifest: malformed Wasm section")
		}
		body := rest[1+n : 1+n+int(size)]
		rest = rest[1+n+int(size):]
		if id != 0 {
			continue
		}
		nameLen, m := binary.Uvarint(body)
		if m <= 0 || nameLen > uint64(len(body)-m) {
			return nil, errors.New("manifest: malformed Wasm custom section name")
		}
		if string(body[m:m+int(nameLen)]) == WasmSection {
			return body[m+int(nameLen):], nil
		}
	}
	return nil, fmt.Errorf("manifest: no %s custom section", WasmSection)
}
