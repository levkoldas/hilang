// Package attest implements the supply-chain, replay, cryptography and
// privacy passes of §20.8 over the module itself: an in-toto/SLSA
// provenance statement for the module's CORE with every library module it
// resolved as a dependency, verification of pinned dependency digests,
// minimization of std::replay recordings with the program's own failure
// predicate, constant-time and functional-correctness checks of @[crypto]
// functions, and sensitivity and budget checks of std::privacy releases.
package attest

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
)

// DiagCode is the diagnostic code of the attestation passes.
const DiagCode = "domain-attest"

// Digest algorithm name in statements: HILANG's content addresses
// (choices.md C7).
const digestAlg = "blake2b256"

// Statement is an in-toto Statement v1 with a SLSA provenance v1
// predicate.
type Statement struct {
	Type          string     `json:"_type"`
	Subject       []Resource `json:"subject"`
	PredicateType string     `json:"predicateType"`
	Predicate     Provenance `json:"predicate"`
}

// Resource is a named artifact and its digests.
type Resource struct {
	Name   string            `json:"name"`
	Digest map[string]string `json:"digest"`
}

// Provenance is the SLSA v1 provenance predicate.
type Provenance struct {
	BuildDefinition struct {
		BuildType            string            `json:"buildType"`
		ExternalParameters   map[string]string `json:"externalParameters"`
		ResolvedDependencies []Resource        `json:"resolvedDependencies"`
	} `json:"buildDefinition"`
	RunDetails struct {
		Builder struct {
			ID string `json:"id"`
		} `json:"builder"`
	} `json:"runDetails"`
}

// Envelope is a DSSE envelope. HILANG emits it unsigned: a signature is
// added by the signing tool configured for a release, never by a key the
// compiler would have to hold.
type Envelope struct {
	PayloadType string   `json:"payloadType"`
	Payload     string   `json:"payload"`
	Signatures  []string `json:"signatures"`
}

// Dependencies are the library modules the module resolved, with the
// content address of each one's checked CORE.
func Dependencies(md *core.ModuleData) ([]Resource, error) {
	var paths []string
	for i := range md.Decls {
		name := md.Decls[i].Name
		if !strings.HasPrefix(name, "std::") {
			continue
		}
		path := name // an import names its module
		if md.Decls[i].Kind != "import" {
			path = name[:strings.LastIndex(name, "::")]
		}
		if !slices.Contains(paths, path) {
			paths = append(paths, path)
		}
	}
	slices.Sort(paths)
	out := make([]Resource, 0, len(paths))
	for _, p := range paths {
		m, _, _, err := core.StdModule(p)
		if err != nil {
			return nil, fmt.Errorf("attest: resolving %s: %w", p, err)
		}
		out = append(out, Resource{Name: p, Digest: map[string]string{digestAlg: hash.Bytes(m.Data).String()}})
	}
	return out, nil
}

// Provenance builds the module's provenance statement: its subject the
// module's CORE, its dependencies every library module it resolved.
func NewStatement(md *core.ModuleData) (Statement, error) {
	deps, err := Dependencies(md)
	if err != nil {
		return Statement{}, err
	}
	s := Statement{Type: "https://in-toto.io/Statement/v1", PredicateType: "https://slsa.dev/provenance/v1",
		Subject: []Resource{{Name: md.Module, Digest: map[string]string{digestAlg: hash.Bytes(core.Encode(*md)).String()}}}}
	s.Predicate.BuildDefinition.BuildType = "https://hilang.dev/hic/core/v1"
	s.Predicate.BuildDefinition.ExternalParameters = map[string]string{"module": md.Module, "source": md.Source.String()}
	s.Predicate.BuildDefinition.ResolvedDependencies = deps
	s.Predicate.RunDetails.Builder.ID = "https://hilang.dev/hic"
	return s, nil
}

// Emit is the module's provenance as an unsigned DSSE envelope; it is
// verified before it is returned.
func Emit(md *core.ModuleData) ([]byte, Statement, error) {
	s, err := NewStatement(md)
	if err != nil {
		return nil, s, err
	}
	payload, err := json.Marshal(s)
	if err != nil {
		return nil, s, err
	}
	env := Envelope{PayloadType: "application/vnd.in-toto+json", Payload: base64.StdEncoding.EncodeToString(payload), Signatures: []string{}}
	out, err := json.MarshalIndent(env, "", "  ")
	if err != nil {
		return nil, s, err
	}
	if _, err := Verify(md, out); err != nil {
		return nil, s, err
	}
	return out, s, nil
}

// Verify checks an envelope against the module: its subject digest must
// be the module's CORE and every dependency digest the library module the
// compiler resolves now. It returns the number of digests checked.
func Verify(md *core.ModuleData, envelope []byte) (int, error) {
	var env Envelope
	if err := json.Unmarshal(envelope, &env); err != nil {
		return 0, fmt.Errorf("attest: malformed envelope: %w", err)
	}
	payload, err := base64.StdEncoding.DecodeString(env.Payload)
	if err != nil {
		return 0, fmt.Errorf("attest: malformed payload: %w", err)
	}
	var got Statement
	if err := json.Unmarshal(payload, &got); err != nil {
		return 0, fmt.Errorf("attest: malformed statement: %w", err)
	}
	want, err := NewStatement(md)
	if err != nil {
		return 0, err
	}
	if len(got.Subject) != 1 || got.Subject[0].Digest[digestAlg] != want.Subject[0].Digest[digestAlg] {
		return 0, fmt.Errorf("attest: the statement's subject is not this module")
	}
	gd, wd := got.Predicate.BuildDefinition.ResolvedDependencies, want.Predicate.BuildDefinition.ResolvedDependencies
	if len(gd) != len(wd) {
		return 0, fmt.Errorf("attest: the statement lists %d dependencies, the module resolves %d", len(gd), len(wd))
	}
	for i := range gd {
		if gd[i].Name != wd[i].Name || gd[i].Digest[digestAlg] != wd[i].Digest[digestAlg] {
			return 0, fmt.Errorf("attest: dependency %s has digest %s, the resolved one %s", gd[i].Name, gd[i].Digest[digestAlg], wd[i].Digest[digestAlg])
		}
	}
	return 1 + len(gd), nil
}

// Pin is a dependency digest a declaration pins with
// `@[material("std::list", "<digest>")]`.
type Pin struct {
	Decl   *core.Decl
	Module string
	Digest string
}

// Pins reads the module's pinned dependency digests.
func Pins(v *domains.View) ([]Pin, error) {
	var out []Pin
	for _, d := range v.Attributed("material") {
		for _, a := range d.Attributes {
			if domains.AttributeName(a) != "material" {
				continue
			}
			args := domains.AttributeArgs(a)
			if len(args) != 2 {
				return nil, domains.Diagnostic(DiagCode, d.Span, "@[material] takes a library module and its digest")
			}
			for i := range args {
				if u, err := strconv.Unquote(args[i]); err == nil {
					args[i] = u
				}
			}
			out = append(out, Pin{Decl: d, Module: args[0], Digest: args[1]})
		}
	}
	return out, nil
}

// CheckPins verifies every pinned dependency (provenance-verify): the
// module must resolve the pinned library module, with exactly the pinned
// digest. A mismatch is rejected at the declaration that pins it: the
// toolchain's library is not the one the build was reviewed with.
func CheckPins(v *domains.View, pins []Pin) (map[string]any, error) {
	deps, err := Dependencies(v.Data)
	if err != nil {
		return nil, err
	}
	out := map[string]any{}
	for _, p := range pins {
		i := slices.IndexFunc(deps, func(r Resource) bool { return r.Name == p.Module })
		if i < 0 {
			return nil, domains.Diagnostic(DiagCode, p.Decl.Span, "pinned material %s is not a dependency of the module", p.Module)
		}
		if got := deps[i].Digest[digestAlg]; got != p.Digest {
			return nil, domains.Diagnostic(DiagCode, p.Decl.Span, "pinned material %s has digest %s, the toolchain resolves %s", p.Module, p.Digest, got)
		}
		out[p.Module] = p.Digest
	}
	return out, nil
}
