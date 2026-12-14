package manifest

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
)

// KeyProvenance holds the build provenance hibuild embeds in an artifact:
// a JSON in-toto statement whose subject is the containing artifact itself
// (so it lists none) and whose build definition depends only on the
// action, never on the machine that executed it.
const KeyProvenance = "provenance"

// SLSA identifiers of the statements hibuild writes.
const (
	StatementType   = "https://in-toto.io/Statement/v1"
	PredicateType   = "https://slsa.dev/provenance/v1"
	BuildType       = "https://hilang.dev/hibuild/v1"
	DigestAlgorithm = "blake2b256"
)

// Statement is an in-toto statement carrying SLSA v1.1 build provenance.
type Statement struct {
	Type          string               `json:"_type"`
	Subject       []ResourceDescriptor `json:"subject"`
	PredicateType string               `json:"predicateType"`
	Predicate     struct {
		BuildDefinition BuildDefinition `json:"buildDefinition"`
		RunDetails      RunDetails      `json:"runDetails"`
	} `json:"predicate"`
}

// ResourceDescriptor names an artifact by digest, or carries content.
type ResourceDescriptor struct {
	Name    string            `json:"name"`
	Digest  map[string]string `json:"digest,omitempty"`
	Content []byte            `json:"content,omitempty"`
}

// BuildDefinition is what the action was asked to do.
type BuildDefinition struct {
	BuildType            string               `json:"buildType"`
	ExternalParameters   map[string]any       `json:"externalParameters"`
	InternalParameters   map[string]any       `json:"internalParameters"`
	ResolvedDependencies []ResourceDescriptor `json:"resolvedDependencies"`
}

// RunDetails is who ran the action and what it observed.
type RunDetails struct {
	Builder struct {
		ID string `json:"id"`
	} `json:"builder"`
	Metadata struct {
		InvocationID string `json:"invocationId"`
	} `json:"metadata"`
	Byproducts []ResourceDescriptor `json:"byproducts"`
}

// CheckStatement checks a statement's SLSA shape.
func CheckStatement(st *Statement) error {
	switch {
	case st.Type != StatementType:
		return fmt.Errorf("statement type %q, want %s", st.Type, StatementType)
	case st.PredicateType != PredicateType:
		return fmt.Errorf("predicate type %q, want %s", st.PredicateType, PredicateType)
	case st.Predicate.BuildDefinition.BuildType != BuildType:
		return fmt.Errorf("build type %q, want %s", st.Predicate.BuildDefinition.BuildType, BuildType)
	case st.Predicate.RunDetails.Builder.ID == "":
		return errors.New("provenance names no builder")
	}
	return nil
}

// verifyProvenance checks embedded provenance: a well-formed statement
// whose resolved dependencies include the compiled source.
func (m *Manifest) verifyProvenance(rep *Report) {
	v, ok := m.Fields[KeyProvenance]
	if !ok {
		return
	}
	text, ok := v.([]byte)
	if !ok {
		rep.record("provenance", errors.New("provenance is not a byte string"))
		return
	}
	var st Statement
	err := json.Unmarshal(text, &st)
	if err == nil {
		err = CheckStatement(&st)
	}
	if err == nil && len(st.Subject) != 0 {
		err = errors.New("embedded provenance names subjects; its subject is the artifact itself")
	}
	if err == nil && !slices.ContainsFunc(st.Predicate.BuildDefinition.ResolvedDependencies, func(d ResourceDescriptor) bool {
		return d.Digest[DigestAlgorithm] == m.Source.String()
	}) {
		err = errors.New("provenance does not list the compiled source among its dependencies")
	}
	rep.record("provenance", err)
}
