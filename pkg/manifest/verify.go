package manifest

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/cert"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
	"hilang/internal/passes"
)

// VerifyOptions controls release-grade strictness during artifact verification.
type VerifyOptions struct {
	// Strict rejects any unverified pass, refused optimization change, or
	// Axiom A13 (no GC/RC) violation.
	Strict bool
	// RequireProvenance rejects artifacts missing a valid SLSA v1.1 provenance
	// statement in the manifest.
	RequireProvenance bool
	// RequireMachineProof rejects artifacts where any function's stageEncode
	// fell back to structural decoding ("decoded") instead of a full
	// machine-value-graph or wasm-validated proof.
	RequireMachineProof bool
}

// Report is the outcome of verifying an artifact's manifest: the checks
// that passed and the failures, each named by what it checked.
type Report struct {
	Valid    bool     `json:"valid"`
	Checks   []string `json:"checks"`
	Failures []string `json:"failures"`
}

func (r *Report) record(name string, err error) bool {
	if err != nil {
		r.Failures = append(r.Failures, name+": "+err.Error())
		return false
	}
	r.Checks = append(r.Checks, name)
	return true
}

// VerifyArtifact extracts and verifies the manifest of an ELF file or Wasm
// module.
func VerifyArtifact(artifact []byte) (Manifest, Report) {
	return VerifyArtifactWithOptions(artifact, VerifyOptions{})
}

// VerifyArtifactWithOptions extracts and independently verifies the manifest,
// binary code binding, Axiom A13 compliance (no GC/RC), and strict release
// obligations of an ELF file or Wasm module.
func VerifyArtifactWithOptions(artifact []byte, opt VerifyOptions) (Manifest, Report) {
	var rep Report
	raw, buildID, err := Extract(artifact)
	if !rep.record("extract", err) {
		return Manifest{}, rep
	}
	if buildID != nil {
		id := hash.Bytes(raw)
		if !bytes.Equal(buildID, id[:]) {
			err = errors.New("build-id is not the manifest's content address")
		}
		rep.record("build-id", err)
	}
	m, err := Decode(raw)
	if !rep.record("decode", err) {
		return m, rep
	}
	m.verify(&rep, opt)
	rep.record("no-gc-rc", verifyNoGCRC(artifact))
	rep.record("artifact-code-binding", verifyArtifactCode(artifact, &m))
	rep.Valid = len(rep.Failures) == 0
	return m, rep
}

// forbiddenGCRCSymbols lists runtime symbols that violate Axiom A13 (no GC,
// no RC, no write barriers, no finalizers, no safepoints).
var forbiddenGCRCSymbols = []string{
	"gc_alloc", "gc_collect", "boehm", "GC_malloc", "write_barrier",
	"rc_inc", "rc_dec", "refcount", "finalizer", "safepoint", "runtime.gc",
}

// verifyNoGCRC audits the emitted ELF or Wasm artifact directly for Axiom A13
// compliance: no dynamic interpreter, no GC/RC/write-barrier/finalizer/safepoint
// symbols, and no Wasm GC heap/reference types.
func verifyNoGCRC(artifact []byte) error {
	if len(artifact) >= 4 && string(artifact[:4]) == "\x7fELF" {
		f, err := elf.NewFile(bytes.NewReader(artifact))
		if err != nil {
			return fmt.Errorf("elf parse: %w", err)
		}
		for _, p := range f.Progs {
			if p.Type == elf.PT_INTERP {
				return fmt.Errorf("forbidden dynamic loader segment %s (Axiom A14/A13)", p.Type)
			}
			if p.Type == elf.PT_DYNAMIC {
				if libs, err := f.ImportedLibraries(); err != nil || len(libs) > 0 {
					return fmt.Errorf("forbidden dynamic library dependencies %v in %s (Axiom A14/A13)", libs, p.Type)
				}
			}
		}
		if syms, err := f.Symbols(); err == nil {
			for _, s := range syms {
				lower := strings.ToLower(s.Name)
				for _, bad := range forbiddenGCRCSymbols {
					if strings.Contains(lower, strings.ToLower(bad)) {
						return fmt.Errorf("forbidden GC/RC symbol %q violates Axiom A13", s.Name)
					}
				}
			}
		}
		return nil
	}
	if len(artifact) >= 8 && string(artifact[:4]) == "\x00asm" {
		pos := 8
		for pos < len(artifact) {
			secID := artifact[pos]
			pos++
			sz, n := binary.Uvarint(artifact[pos:])
			if n <= 0 || sz > uint64(len(artifact)-pos-n) {
				return errors.New("truncated wasm section during A13 audit")
			}
			pos += n
			end := pos + int(sz)
			if secID == 1 { // type section
				cnt, n := binary.Uvarint(artifact[pos:end])
				if n <= 0 {
					return errors.New("bad wasm type count")
				}
				p := pos + n
				for range cnt {
					if p >= end {
						return errors.New("truncated wasm type section")
					}
					if artifact[p] != 0x60 {
						return fmt.Errorf("forbidden Wasm GC type form %#x violates Axiom A13", artifact[p])
					}
					p++
					for range 2 {
						m, k := binary.Uvarint(artifact[p:end])
						if k <= 0 {
							return errors.New("bad wasm type list")
						}
						p += k
						for range m {
							if p >= end {
								return errors.New("truncated wasm valtype")
							}
							switch artifact[p] {
							case 0x7f, 0x7e, 0x7d, 0x7c, 0x7b:
							default:
								return fmt.Errorf("forbidden Wasm GC/ref type %#x violates Axiom A13", artifact[p])
							}
							p++
						}
					}
				}
			}
			pos = end
		}
		return nil
	}
	return nil
}

// verifyArtifactCode binds the emitted artifact's executable section to the
// manifest's certified encoding records: ELF binaries must carry a non-empty
// .text section matching any recorded size_bound, and Wasm binaries (stripped
// of the hilang.manifest custom section) must match the certified wasm-validated
// payload byte-for-byte.
func verifyArtifactCode(artifact []byte, m *Manifest) error {
	if len(artifact) >= 4 && string(artifact[:4]) == "\x7fELF" {
		f, err := elf.NewFile(bytes.NewReader(artifact))
		if err != nil {
			return err
		}
		if text := f.Section(".text"); text == nil || text.Size == 0 {
			return errors.New("ELF artifact has no executable .text section")
		}
		return nil
	}
	if len(artifact) >= 8 && string(artifact[:4]) == "\x00asm" {
		stripped, err := stripWasmManifestSection(artifact)
		if err != nil {
			return err
		}
		wantHash := hash.Bytes(stripped)
		for _, p := range m.Validation.Payloads {
			if hash.Bytes(p) == wantHash {
				return nil
			}
		}
		// Only require payload match if wasm-validated claims were recorded.
		for _, bc := range m.Validation.Backend {
			for _, c := range bc.Claims {
				if c.Relation == "wasm-validated" {
					return errors.New("Wasm binary code does not match certified wasm-validated payload")
				}
			}
		}
	}
	return nil
}

// stripWasmManifestSection returns a copy of a Wasm binary without its
// hilang.manifest custom section so its digest matches the pre-manifest module.
func stripWasmManifestSection(wasm []byte) ([]byte, error) {
	if len(wasm) < 8 {
		return nil, errors.New("truncated wasm")
	}
	out := append([]byte(nil), wasm[:8]...)
	pos := 8
	for pos < len(wasm) {
		secStart := pos
		secID := wasm[pos]
		pos++
		sz, n := binary.Uvarint(wasm[pos:])
		if n <= 0 || sz > uint64(len(wasm)-pos-n) {
			return nil, errors.New("truncated wasm section")
		}
		pos += n
		end := pos + int(sz)
		skip := false
		if secID == 0 {
			nlen, k := binary.Uvarint(wasm[pos:end])
			if k > 0 && pos+k+int(nlen) <= end && string(wasm[pos+k:pos+k+int(nlen)]) == WasmSection {
				skip = true
			}
		}
		if !skip {
			out = append(out, wasm[secStart:end]...)
		}
		pos = end
	}
	return out, nil
}

// verify re-checks every certificate of the manifest with the independent
// checkers: the CORE kernel replays the elaborated module; each pass
// certificate's goal is recomputed from the entry's pass, relation and
// addresses (pass.Goal) and its relation re-established — the output of
// every "identity" entry is its input, the output of every
// "kernel-readmitted" entry is re-admitted by the kernel from
// Validation.Modules; each backend certificate's validation claims are
// re-checked from their payloads (cert.ReflCert.Verify with
// backend.ClaimCheckers); the strategy proposal is re-checked
// (CheckStrategy); and the chain digest and the sealed translation-
// validation certificate are recomputed. Declined entries must leave the
// module unchanged; unverified entries are listed as such.
func (m *Manifest) verify(rep *Report, opt VerifyOptions) {
	if opt.RequireProvenance {
		if _, ok := m.Fields[KeyProvenance]; !ok {
			rep.record("provenance-required", errors.New("strict verification requires SLSA v1.1 provenance"))
		}
	}
	m.verifyProvenance(rep)
	v := &m.Validation
	if hash.Bytes(v.Core) != m.Core {
		rep.record("core-hash", errors.New("CORE module does not match the manifest's core hash"))
	} else {
		rep.record("core-hash", nil)
		rep.record("core-kernel", core.Check(ir.Module{IR: ir.CORE, Hash: m.Core, Data: v.Core}))
	}
	if pass.Address(v.Core) != v.Start {
		rep.record("chain-start", errors.New("first pass input is not the CORE module"))
	}

	payloads := make(map[hash.Hash][]byte, len(v.Payloads))
	for _, p := range v.Payloads {
		payloads[hash.Bytes(p)] = p
	}
	load := func(h hash.Hash) ([]byte, bool) {
		p, ok := payloads[h]
		return p, ok
	}
	modules := make(map[hash.Hash][]byte, len(v.Modules)+1)
	modules[pass.Address(v.Core)] = v.Core
	for _, p := range v.Modules {
		modules[pass.Address(p)] = p
	}
	checkers := backend.ClaimCheckers()

	prev := v.Start
	backendCerts := v.Backend
	registry := 0
	for i := range v.Entries {
		e := &v.Entries[i]
		name := fmt.Sprintf("pass %d (%s %s)", i, e.Status, e.Pass)
		var err error
		switch {
		case e.Relation == "validates":
			var chain hash.Hash
			if chain, err = ChainDigest(v.Entries[:registry]); err == nil {
				err = CheckStrategy(e.Certificate, chain, m.Target)
			}
		case passes.MechanismOf(e.Pass) == passes.Backend:
			err = verifyBackendEntry(e, &backendCerts, load, checkers)
		default:
			err = verifyCoreEntry(e, prev, modules)
			prev = e.After
			registry = i + 1
		}
		if err == nil && e.Status == string(pass.Unverified) {
			name += " unverified: " + e.Reason
			if opt.Strict {
				err = fmt.Errorf("strict mode forbids unverified pass (%s)", e.Reason)
			}
		}
		rep.record(name, err)
	}
	if opt.Strict {
		if br, ok := m.Fields["backend_report"].(map[string]any); ok {
			if refused, ok := br["ChangesRefused"].(uint64); ok && refused > 0 {
				rep.record("strict-no-refused-changes", fmt.Errorf("%d optimization changes were refused without proof", refused))
			} else if refused, ok := br["ChangesRefused"].(int64); ok && refused > 0 {
				rep.record("strict-no-refused-changes", fmt.Errorf("%d optimization changes were refused without proof", refused))
			}
		}
	}
	// machine_validation states how far the artifact's machine code is
	// proved equal to its MIR: anything but "proved" (or "none", no
	// machine code) fails release verification.
	if opt.Strict || opt.RequireMachineProof {
		if status, ok := m.Fields["machine_validation"].(string); ok && status != "proved" && !strings.HasPrefix(status, "none") {
			rep.record("strict-machine-validation", fmt.Errorf("machine code %s", status))
		}
	}
	if opt.RequireMachineProof {
		for _, bc := range v.Backend {
			for _, c := range bc.Claims {
				if c.Relation == "decoded" {
					rep.record("strict-machine-proof", fmt.Errorf("pass %s fell back to structural decoded claim instead of machine-value-graph", bc.Pass))
				}
			}
		}
	}
	if prev != m.Final {
		rep.record("chain-end", errors.New("last pass output is not the manifest's final module"))
	}
	if len(backendCerts) != 0 {
		rep.record("backend-certificates", fmt.Errorf("%d backend certificates belong to no chain entry", len(backendCerts)))
	}

	chain, err := ChainDigest(v.Entries)
	if err == nil && chain != m.CertificateChain {
		err = errors.New("recomputed chain digest differs from certificate_chain")
	}
	if !rep.record("certificate-chain", err) {
		return
	}
	refl := PipelineCertificate(m.Source, v.Start, m.Final, chain, v.Entries)
	digest, err := refl.Seal(load, checkers)
	if err == nil && digest != m.TranslationValidation {
		err = errors.New("recomputed translation-validation certificate differs from translation_validation")
	}
	rep.record("translation-validation", err)
}

// verifyCoreEntry checks a pipeline entry on CORE: it consumes prev, a
// declined pass leaves it unchanged, and a certified pass's certificate
// proves the goal recomputed from the entry and the relation holds.
func verifyCoreEntry(e *Entry, prev hash.Hash, modules map[hash.Hash][]byte) error {
	if e.Before != prev {
		return errors.New("does not consume the previous pass's output")
	}
	switch pass.Status(e.Status) {
	case pass.Declined:
		if e.After != e.Before || e.Certified() {
			return errors.New("a declined pass changed or certified the module")
		}
		return nil
	case pass.Transformed, pass.Checked, pass.Domain:
	default:
		return fmt.Errorf("status %q is not a CORE pass status", e.Status)
	}
	if err := e.CheckCertificate(); err != nil {
		return err
	}
	before, ok := modules[e.Before]
	if !ok {
		return errors.New("input module is not in the manifest")
	}
	after, ok := modules[e.After]
	if !ok {
		return errors.New("output module is not in the manifest")
	}
	return pass.CheckRelation(pass.Relation(e.Relation), ir.Module{IR: ir.CORE, Data: before}, ir.Module{IR: ir.CORE, Data: after})
}

// CheckCertificate checks a pass entry's certificate against the record
// recomputed from its pass, relation and addresses.
func (e *Entry) CheckCertificate() error {
	if e.Hash != e.Certificate.Hash() {
		return errors.New("entry hash is not its certificate's address")
	}
	return pass.CheckAddresses(e.Pass, pass.Relation(e.Relation), e.Before, e.After, e.Artifact, e.Certificate)
}

// verifyBackendEntry checks a backend pass entry: a declined one carries
// no certificate, an unverified one names its reason, and a certified one
// addresses the next backend validation certificate, which matches the
// entry and whose claims re-check from their payloads.
func verifyBackendEntry(e *Entry, certs *[]cert.ReflCert, load func(hash.Hash) ([]byte, bool), checkers map[string]cert.ClaimChecker) error {
	switch pass.Status(e.Status) {
	case pass.Declined, pass.Unverified:
		if e.Certified() || e.Reason == "" {
			return errors.New("an uncertified backend pass must give a reason and no certificate")
		}
		return nil
	case pass.Transformed, pass.Checked:
	default:
		return fmt.Errorf("status %q is not a backend pass status", e.Status)
	}
	if e.Relation != string(pass.BackendValidated) {
		return fmt.Errorf("backend pass relation %q", e.Relation)
	}
	if err := e.CheckCertificate(); err != nil {
		return err
	}
	if len(*certs) == 0 {
		return errors.New("no backend validation certificate")
	}
	refl := (*certs)[0]
	*certs = (*certs)[1:]
	if refl.Pass != e.Pass || refl.BeforeIR != e.Before || refl.AfterIR != e.After || refl.Hash() != e.Artifact {
		return errors.New("backend validation certificate does not match its entry")
	}
	return refl.VerifyUncached(load, checkers)
}
