package passes

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// DomainClass is what a domain pass does with a module. The registry
// records it per pass, and the manifest status follows from it.
type DomainClass string

const (
	// Transform rewrites CORE; the output is re-admitted by the kernel
	// (status transformed, relation kernel-readmitted).
	Transform DomainClass = "transform"
	// Check accepts the module unchanged (status checked) or rejects it
	// with a core.Diagnostic at the offending source span.
	Check DomainClass = "check"
	// Artifact lowers the module to an artifact that is validated before
	// it is recorded (status domain); --emit writes it (domainEmitter).
	Artifact DomainClass = "artifact"
	// Report computes a report the manifest records in its domain_reports
	// field under the pass's name (status domain).
	Report DomainClass = "report"
)

// domainOutcome is what a domain pass computed.
type domainOutcome struct {
	artifact any              // the CBOR record of the result
	module   *core.ModuleData // Transform: the rewritten module
	fields   map[string]any   // Report: the manifest fields
}

// domainRun runs a domain pass on a module's view. It reports false when
// the module has nothing for the pass, and an error (a core.Diagnostic at
// the source span where one applies) when the module is invalid for it.
type domainRun func(*domains.View) (domainOutcome, bool, error)

// domainPass is one registered domain pass.
type domainPass struct {
	class DomainClass
	run   domainRun
}

// domainEmitter writes one --emit artifact from a module's view. It
// validates the artifact before returning it.
type domainEmitter func(*domains.View) ([]byte, error)

// domainTable is the domain passes of one file: the package implementing
// them, the effects whose operations they read (nil: every performed
// operation), the passes and the --emit artifacts they provide.
type domainTable struct {
	location string
	// subject names what the passes read when it is not the operations
	// of effects (`@[zk]` functions).
	subject  string
	effects  []string
	passes   map[string]domainPass
	emitters map[string]domainEmitter
}

// domainTables lists every file's table. Effects scope each table to the
// operations it reads, so programs whose own effects reuse an operation
// name (State.get) are not read as domain programs; nil leaves the package
// to scope itself (lang reads every performed operation for platform
// checks).
var domainTables = []*domainTable{
	&cgraDomain, &quantumDomain, &federatedDomain, &snnDomain, &amsDomain, &protocolDomain, &txnDomain,
	&grammarDomain, &hlsDomain, &distDomain, &robustDomain, &fairDomain, &agentDomain, &synthDomain,
	&rtDomain, &pplDomain, &fxDomain, &quantDomain, &teeDomain, &shaderDomain, &codecDomain, &onlineDomain, &proofDomain,
	&schedDomain, &temporalDomain, &normsDomain, &p4Domain, &repoDomain, &bdiDomain, &tierDomain,
	&pimDomain, &bootDomain, &linkDomain, &causalDomain, &secureDomain, &formatDomain, &structuredDomain,
	&lambdaDomain, &zkDomain, &ledgerDomain, &tlaDomain, &cfiDomain, &tableDomain, &ltlDomain, &embeddedDomain, &slDomain,
	&fusionDomain, &langDomain, &polyDomain, &linmemDomain, &layoutDomain,
	&netioDomain, &agentloopDomain,
}

// registeredDomain is a domain pass bound to its table.
type registeredDomain struct {
	domainPass
	table *domainTable
}

var domainPasses, domainEmitters = func() (map[string]registeredDomain, map[string]domainEmitter) {
	passes := map[string]registeredDomain{}
	emitters := map[string]domainEmitter{}
	for _, t := range domainTables {
		for name, p := range t.passes {
			if _, dup := passes[name]; dup {
				panic("domain pass " + name + " is registered twice")
			}
			p.run = scoped(t.effects, p.run)
			passes[name] = registeredDomain{domainPass: p, table: t}
		}
		for name, e := range t.emitters {
			if _, dup := emitters[name]; dup {
				panic("domain emitter " + name + " is registered twice")
			}
			emitters[name] = scopedEmitter(t.effects, e)
		}
	}
	return passes, emitters
}()

// DomainClassOf reports the class of a domain pass.
func DomainClassOf(name string) (DomainClass, bool) {
	p, ok := domainPasses[name]
	return p.class, ok
}

// DomainEmits lists the --emit artifacts of the domain passes, sorted.
func DomainEmits() []string { return slices.Sorted(maps.Keys(domainEmitters)) }

// IsDomainEmit reports whether emit names a domain artifact.
func IsDomainEmit(emit string) bool {
	_, ok := domainEmitters[emit]
	return ok
}

// EmitDomain writes the --emit artifact emit of the module's view.
func EmitDomain(emit string, v *domains.View) ([]byte, error) {
	e, ok := domainEmitters[emit]
	if !ok {
		return nil, fmt.Errorf("unknown domain emit %q", emit)
	}
	return e(v)
}

// domainSubject describes what a domain pass needs in a module.
func domainSubject(name string) string {
	if s := domainPasses[name].table.subject; s != "" {
		return s
	}
	if e := domainPasses[name].table.effects; len(e) > 0 {
		return "operation of effect " + strings.Join(e, ", ") + " for this pass"
	}
	return "performed operation this pass reads"
}

// scoped restricts a pass to the events of the given effects.
func scoped(effects []string, run domainRun) domainRun {
	if effects == nil {
		return run
	}
	return func(v *domains.View) (domainOutcome, bool, error) {
		return run(v.Select(effects...))
	}
}

func scopedEmitter(effects []string, e domainEmitter) domainEmitter {
	if effects == nil {
		return e
	}
	return func(v *domains.View) ([]byte, error) { return e(v.Select(effects...)) }
}

// single requires exactly one program for an --emit artifact.
func single(emit, what string, n int) error {
	if n != 1 {
		return fmt.Errorf("--emit %s needs exactly one %s, the module has %d", emit, what, n)
	}
	return nil
}
