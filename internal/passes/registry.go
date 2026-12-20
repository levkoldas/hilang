package passes

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"hilang/internal/backend"
	"hilang/internal/cbor"
	"hilang/internal/core"
	"hilang/internal/ir"
	"hilang/internal/pass"
)

// Mechanism is what implements a registered pass on HILANG.
type Mechanism string

const (
	// Frontend: a §4.3 pass. It ran while the source was parsed and
	// elaborated; on CORE it re-checks what it established and records the
	// facts it contributed, without changing the module.
	Frontend Mechanism = "frontend"
	// Core: a CORE mid-end rewrite (core/midend.go), checked by kernel
	// re-admission of its output, or proof erasure, checked by
	// recomputing it from the admitted input.
	Core Mechanism = "core"
	// Domain: a domain pass (internal/domains) over the module's typed
	// domain view; its DomainClass says whether it transforms CORE,
	// checks, lowers to an artifact, or reports.
	Domain Mechanism = "domain"
	// Backend: a stage of the native backend, certified from the claims
	// of its validation records (compiler.backendCertificates).
	Backend Mechanism = "backend"
	// None: nothing implements the pass on HILANG CORE; the pipeline records
	// it as declined.
	None Mechanism = "none"
)

// erasurePass is the CORE implementation of check-erasure.
const erasurePass = "check-erasure"

// inplacePass is the mid-end's uniqueness-based in-place update, which
// runs at every level (Plan).
const inplacePass = "inplace-update"

// MechanismOf reports what implements the named pass.
func MechanismOf(name string) Mechanism {
	switch {
	case slices.Contains(frontendOrder, name):
		return Frontend
	case slices.Contains(core.MidendPasses, name) || name == erasurePass || coreAliases[name] != "":
		return Core
	case backendStages[name] != nil:
		return Backend
	}
	if _, ok := domainPasses[name]; ok {
		return Domain
	}
	return None
}

// coreAliases are inventory passes whose rewrite is a CORE mid-end pass
// under another name: the §13.2 deterministic-reclamation passes are the
// mid-end's FP² in-place update and last-use array release, and
// self-opt-jit's guarded specialization on observed facts is
// pre-minversion's multi-versioning. Each runs the mid-end pass alone;
// after the mid-end ran it under its own name it finds nothing left and
// records the module checked.
var coreAliases = map[string]string{
	"fp2-inplace":        "inplace-update",
	"linear-drop-insert": "lifetime-place",
	"self-opt-jit":       "pre-minversion",
}

// midendImplementation is the mid-end pass that implements a Core pass.
func midendImplementation(name string) string {
	if impl := coreAliases[name]; impl != "" {
		return impl
	}
	return name
}

// backendStages maps each pass the native backend implements to the
// backend stages (backend.PassValidation.Pass) whose records certify it.
var backendStages = map[string][]string{
	"law-egraph": {"aegraph", "pipeline"}, "speculate-pure": {"aegraph", "pipeline"}, "licm": {"aegraph", "pipeline"},
	"dead-total-dce": {"dce", "pipeline"},
	"modref-precise": {"memory", "pipeline", "call-summary"}, "alias-eliminate": {"memory", "pipeline"},
	"inline-budget":   {"inline"},
	"superopt-block":  {"superopt"},
	"unroll-by-grade": {"unroll", "pipeline"},
	"vectorize":       {"vectorize", "pipeline"}, "simd-synth": {"vectorize", "pipeline", "build"},
	"branch-shape": {"cfg", "pipeline"}, "ct-branchless": {"cfg", "pipeline"},
	"copy-elide": {"regalloc", "encode"}, "reg-pressure": {"regalloc", "encode"}, "pbqp-regalloc": {"regalloc", "encode"},
	"stack-color":  {"regalloc", "encode"},
	"cold-layout":  {"layout"},
	"region-arena": {"regions"},
	// §13.2/§14.3: one heap reset per region at its exit, which also moves
	// a whole region with one pointer and no per-object writes.
	"region-reset-place": {"regions"}, "region-transfer": {"regions"},
	"simd-lower": {"vectorize", "pipeline"},
	// §30.4: the deterministic-reclamation checks verify the final MIR.
	"linear-drop-verify": {"reclaim-drop"}, "region-reset-verify": {"reclaim-region"},
	"ownership-alignment-check": {"reclaim-align"}, "no-implicit-reclaim-check": {"reclaim-implicit"},
	"evidence-inline": {"build"}, "exn-to-join": {"build"}, "io-syscall-lower": {"build"}, "session-lower": {"build"},
	"handler-specialize": {"build"}, "unbox": {"build"}, "sentinel-repr": {"build"}, "tag-minimize": {"build"},
	"no-alloc-verify": {"noalloc"},
	"ct-restrict":     {"ct"},
	"cf-protect":      {"cf-protect"},
	"flow-check-ir":   {"flow"},
	"size-budget":     {"size"},
	"wcet-report":     {"ssa"}, "grade-propagate": {"ssa"},
}

// BackendStages returns the backend stages that implement a backend pass.
func BackendStages(name string) []string { return slices.Clone(backendStages[name]) }

// implementations names the module behind each frontend, CORE and backend
// pass (domain passes name their package in their domainTable).
var implementations = map[string]string{
	"lex": "internal/syntax/lexer.go", "parse": "internal/syntax/expr.go", "layout": "internal/syntax/parser.go",
	"expand": "internal/syntax/expand.go", "names": "internal/core/modules.go", "elaborate": "internal/core/elaborator.go",
	"unify": "internal/core/unify.go", "refine": "internal/core/refinement.go", "effects": "internal/core/effects.go",
	"grades": "internal/core/effects.go", "linear": "internal/core/qtt.go", "sessions": "internal/core/sessions.go",
	"capabilities": "internal/core/qtt.go", "flow": "internal/core/flow.go", "termination": "internal/core/termination.go",
	"coverage": "internal/core/coverage.go", "laws": "internal/core/laws.go", "repr": "internal/core/repr.go",
	"core-check": "internal/core/validate.go", "seal": "internal/core/seal.go",
	erasurePass: "internal/core/validate.go",
}

// ImplementationFor returns the module implementing a pass.
func ImplementationFor(name string) (string, bool) {
	switch MechanismOf(name) {
	case Core:
		if name == erasurePass {
			return implementations[name], true
		}
		if impl := coreAliases[name]; impl != "" {
			return "internal/core/midend.go (" + impl + ")", true
		}
		return "internal/core/midend.go", true
	case Backend:
		return "internal/backend (stages " + strings.Join(backendStages[name], ", ") + ")", true
	case Domain:
		return domainPasses[name].table.location + " (" + string(domainPasses[name].class) + ")", true
	case Frontend:
		return implementations[name], true
	}
	return "", false
}

// DeclineReason is the manifest reason of a pass with no implementation.
const DeclineReason = "no implementation on HILANG CORE"

// declineReasons are the passes no supported target can implement, with
// why (implementation.md §13.5): their manifest reason replaces
// DeclineReason.
var declineReasons = map[string]string{
	"rdma-lower": "no supported target can post RDMA queue-pair operations: a queue pair is reached only through " +
		"a vendor user-space provider (rdma-core's libibverbs with the device's mlx5, efa, bnxt_re… driver, which maps " +
		"the adapter's doorbell pages and writes work-queue entries in the device's own format); HILANG programs are static " +
		"and make only the system calls their effects declare, and the uverbs ioctl ABI leaves the work-request layout to " +
		"each provider, so no RDMA code can be emitted without linking a vendor driver",
	"nic-offload": "no supported target declares a NIC: x86-64, AArch64 and RISC-V Linux programs reach checksum, " +
		"segmentation and framing offloads only through the kernel's socket stack (ethtool features the administrator " +
		"sets, not code a program emits), std has no socket effect whose framing could move, and the wasm and bpf " +
		"targets run on no NIC; a SmartNIC or DPU is programmed through its vendor SDK, which no HILANG target links",
}

// declineReason is the manifest reason of a pass with no implementation.
func declineReason(name string) string {
	if r := declineReasons[name]; r != "" {
		return r
	}
	return DeclineReason
}

// dependencies returns what a pass must run after: the frontend is a
// sequence; the CORE mid-end runs on sealed CORE in its own order and
// proof erasure ends it; domain passes read sealed CORE, and the mid-end
// starts after the domain transforms; the backend consumes the mid-end's
// final module.
func dependencies(s Spec) []string {
	switch MechanismOf(s.Name) {
	case Frontend:
		if i := slices.Index(frontendOrder, s.Name); i > 0 {
			return []string{frontendOrder[i-1]}
		}
	case Core:
		if s.Name == erasurePass {
			// The kernel re-admits a domain transform's output with the
			// module's proofs, so every domain transform and every CORE
			// mid-end pass (including aliases) runs before proofs are erased.
			deps := make([]string, 0, 1+len(coreAliases)+len(domainPasses))
			deps = append(deps, core.MidendPasses[len(core.MidendPasses)-1])
			deps = append(deps, slices.Sorted(maps.Keys(coreAliases))...)
			return append(deps, domainTransforms()...)
		}
		if impl := coreAliases[s.Name]; impl != "" {
			return []string{impl}
		}
		if i := slices.Index(core.MidendPasses, s.Name); i > 0 {
			return []string{core.MidendPasses[i-1]}
		}
		// The mid-end optimizes the code domain transforms generate
		// (fused loops, derivatives, lowered tensors) like the program's
		// own, so it starts after every one of them.
		return append([]string{lastFrontend}, domainTransforms()...)
	case Domain:
		deps := []string{lastFrontend}
		if dp, ok := domainPasses[s.Name]; ok && dp.class == Transform && dp.table != nil {
			for sibling, sp := range dp.table.passes {
				if sp.class == Check || sp.class == Report {
					deps = append(deps, sibling)
				}
			}
			slices.Sort(deps[1:])
		}
		return deps
	case Backend:
		return []string{erasurePass}
	}
	return nil
}

// domainTransforms lists the domain passes of class Transform, sorted.
func domainTransforms() []string {
	var out []string
	for _, name := range slices.Sorted(maps.Keys(domainPasses)) {
		if domainPasses[name].class == Transform {
			out = append(out, name)
		}
	}
	return out
}

// frontendOrder is the §4.3 sequence F1…F20.
var frontendOrder = FrontendNames()

// lastFrontend is F20, after which CORE is sealed.
const lastFrontend = "seal"

// registered is one inventory entry bound to its mechanism.
type registered struct {
	spec   Spec
	mech   Mechanism
	domain domainPass
}

func (p *registered) Name() string        { return p.spec.Name }
func (p *registered) DependsOn() []string { return dependencies(p.spec) }

func (p *registered) In() ir.IRKind {
	if p.mech == Backend {
		if slices.Contains(backendStages[p.spec.Name], "build") {
			return ir.CORE
		}
		return ir.MIR
	}
	return ir.CORE
}

func (p *registered) Out() ir.IRKind {
	if p.mech == Backend {
		if s := backendStages[p.spec.Name]; slices.Contains(s, "regalloc") || slices.Contains(s, "layout") {
			return ir.LIR
		}
		return ir.MIR
	}
	return ir.CORE
}

func (p *registered) Preconditions() []pass.Invariant {
	return []pass.Invariant{pass.Addressed, pass.CoreDecodes}
}

func (p *registered) Postconditions() []pass.Invariant {
	return []pass.Invariant{pass.Addressed, pass.CoreDecodes}
}

func (p *registered) Rewrites() pass.Relation {
	switch {
	case p.spec.Name == erasurePass:
		return pass.ProofErased
	case p.mech == Core, p.mech == Domain && p.domain.class == Transform:
		return pass.KernelReadmitted
	}
	return ""
}

// refused is the outcome of a rewrite whose certification failed: a
// check of the kernel rejecting the rewritten module declines the rewrite
// (the module stays as it was); any other failure is the pass's.
func refused(m ir.Module, name string, err error) (pass.Outcome, error) {
	if errors.As(err, new(*core.AdmissionError)) {
		return declined(m, "rewrite refused: kernel re-admission: "+err.Error()), nil
	}
	return pass.Outcome{}, fmt.Errorf("%s: %w", name, err)
}

func declined(m ir.Module, reason string) pass.Outcome {
	return pass.Outcome{Module: m, Status: pass.Declined, Reason: reason}
}

func (p *registered) Run(c *pass.Context, m ir.Module) (pass.Outcome, error) {
	switch p.mech {
	case Frontend:
		input, err := c.CorePassInput(m.Data)
		if err != nil {
			return pass.Outcome{}, err
		}
		_, artifact, _, err := input.Run(p.spec.Name)
		if err != nil {
			return pass.Outcome{}, err
		}
		return pass.Outcome{Module: m, Status: pass.Checked, Artifact: cbor.EncodeMaps(artifact)}, nil
	case Core:
		return p.runCore(c, m)
	case Domain:
		return p.runDomain(c, m)
	case Backend:
		return declined(m, "runs in the native backend, certified from its validation records"), nil
	}
	return declined(m, declineReason(p.spec.Name)), nil
}

// runCore runs a CORE mid-end pass or proof erasure. An unchanged result is
// a check of the module; a changed one is re-encoded CORE.
func (p *registered) runCore(c *pass.Context, m ir.Module) (pass.Outcome, error) {
	var (
		out      core.ModuleData
		artifact any
	)
	if p.spec.Name == erasurePass {
		// Erase from a fresh decode: the shared tree carries what the
		// kernel check annotated, which is not part of the module.
		md, err := core.DecodeData(m.Data)
		if err != nil {
			return pass.Outcome{}, err
		}
		var erased int
		out, erased = core.EraseProofs(md)
		artifact = map[string]any{"erased": uint64(erased)}
	} else {
		input, err := c.CorePassInput(m.Data)
		if err != nil {
			return pass.Outcome{}, err
		}
		var changed bool
		if out, artifact, changed, err = input.Run(midendImplementation(p.spec.Name)); err != nil {
			return pass.Outcome{}, err
		}
		if !changed {
			return pass.Outcome{Module: m, Status: pass.Checked, Artifact: cbor.EncodeMaps(artifact)}, nil
		}
		// The kernel's re-admission searches nothing: what it asks of
		// the rewritten terms is recorded first, the conditions a
		// rewrite states under new hypotheses (a multi-versioning guard)
		// proved there (Recertify). A rewrite the kernel's checks reject,
		// or whose conditions the prover cannot certify, is refused, as
		// its re-admission would refuse it.
		if out, err = core.Recertify(out); err != nil {
			if d := (core.Diagnostic{}); errors.As(err, &d) {
				return declined(m, "rewrite refused: "+d.Error()), nil
			}
			return refused(m, p.spec.Name, err)
		}
	}
	data := core.Encode(out)
	if string(data) == string(m.Data) {
		return pass.Outcome{Module: m, Status: pass.Checked, Artifact: cbor.EncodeMaps(artifact)}, nil
	}
	return pass.Outcome{
		Module:   ir.Module{IR: m.IR, Data: data, Hash: pass.Address(data)},
		Status:   pass.Transformed,
		Artifact: cbor.EncodeMaps(artifact),
	}, nil
}

// runDomain runs a domain pass on the module's view. A transform's output
// is re-encoded CORE (unchanged output is a check of the module); a check
// that accepts records checked; artifacts, reports and analyses record
// their result, and a report its manifest fields.
func (p *registered) runDomain(c *pass.Context, m ir.Module) (pass.Outcome, error) {
	view, err := c.DomainView(m.Data)
	if err != nil {
		return pass.Outcome{}, err
	}
	out, ok, err := p.domain.run(view)
	if err != nil {
		return pass.Outcome{}, err
	}
	if !ok {
		return declined(m, "the module has no "+domainSubject(p.spec.Name)), nil
	}
	artifact := cbor.EncodeMaps(out.artifact)
	switch p.domain.class {
	case Transform:
		if out.module == nil {
			return pass.Outcome{}, fmt.Errorf("transform %s returned no module", p.spec.Name)
		}
		// The rewritten terms may need conditions proved under new
		// hypotheses; the kernel replays whatever is added.
		md, err := core.Recertify(*out.module)
		if err != nil {
			return refused(m, p.spec.Name, err)
		}
		data := core.Encode(md)
		if string(data) == string(m.Data) {
			return pass.Outcome{Module: m, Status: pass.Checked, Artifact: artifact}, nil
		}
		return pass.Outcome{
			Module: ir.Module{IR: m.IR, Data: data, Hash: pass.Address(data)}, Status: pass.Transformed, Artifact: artifact,
		}, nil
	case Check:
		return pass.Outcome{Module: m, Status: pass.Checked, Artifact: artifact}, nil
	case Report:
		return pass.Outcome{Module: m, Status: pass.Domain, Artifact: artifact, Fields: out.fields}, nil
	}
	return pass.Outcome{Module: m, Status: pass.Domain, Artifact: artifact}, nil
}

// NewRegistry registers every inventory pass with its mechanism, ranked by
// document order among passes with satisfied dependencies.
func NewRegistry() (*pass.Registry, error) {
	r := pass.NewRegistry()
	for _, spec := range passSpecs {
		p := &registered{spec: spec, mech: MechanismOf(spec.Name)}
		if p.mech == Domain {
			p.domain = domainPasses[spec.Name].domainPass
		}
		if err := r.Register(p, spec.Order); err != nil {
			return nil, fmt.Errorf("register pass %s: %w", spec.Name, err)
		}
	}
	if _, err := r.Order(); err != nil {
		return nil, err
	}
	return r, nil
}

// FrontendNames returns frontend pass names in document order.
func FrontendNames() []string { return namesFor(func(s Spec) bool { return s.Phase == "frontend" }) }

// MidendNames returns mid-end pass names in document order.
func MidendNames() []string { return namesFor(func(s Spec) bool { return s.Phase == "midend" }) }

// AllNames returns all pass names in document order.
func AllNames() []string { return namesFor(func(Spec) bool { return true }) }

// BackendPassNames returns the passes the native backend implements, in
// document order.
func BackendPassNames() []string {
	return namesFor(func(s Spec) bool { return MechanismOf(s.Name) == Backend })
}

func namesFor(keep func(Spec) bool) []string {
	var out []string
	for _, s := range passSpecs {
		if keep(s) {
			out = append(out, s.Name)
		}
	}
	return out
}

// Step is one pass of an optimization level's plan. A disabled step is
// recorded as declined with Reason and not run.
type Step struct {
	Name    string
	Enabled bool
	Reason  string
}

var levelPlans sync.Map // int → []Step

// Plan returns every registered pass in dependency order with whether it
// runs at optimization level opt. Checks and analyses run at every level
// (§4.3 rule 4), proof erasure included; so does the uniqueness-based
// in-place update (inplace-update and its alias fp2-inplace), a lowering
// that gives a uniquely owned value's update its O(1) cost rather than an
// optimization; the other CORE mid-end rewrites run at opt ≥ 1; a backend
// pass runs when one of its stages is one the backend runs at opt
// (backend.StagesAt, the single source of truth); a pass with no
// implementation is declined.
func Plan(opt int) ([]Step, error) {
	opt = min(max(opt, 0), backend.MaxOpt)
	if p, ok := levelPlans.Load(opt); ok {
		return slices.Clone(p.([]Step)), nil
	}
	r, err := NewRegistry()
	if err != nil {
		return nil, err
	}
	order, err := r.Order()
	if err != nil {
		return nil, err
	}
	runs := backend.StagesAt(opt)
	plan := make([]Step, len(order))
	for i, name := range order {
		step := Step{Name: name, Enabled: true}
		switch MechanismOf(name) {
		case Core:
			if opt == 0 && name != erasurePass && midendImplementation(name) != inplacePass {
				step.Enabled, step.Reason = false, "disabled at --opt=0"
			}
		case Backend:
			stages := backendStages[name]
			if !slices.ContainsFunc(stages, func(s string) bool { return slices.Contains(runs, s) }) {
				step.Enabled, step.Reason = false, fmt.Sprintf("backend stage %s does not run at --opt=%d", strings.Join(stages, "/"), opt)
			}
		case None:
			step.Enabled, step.Reason = false, declineReason(name)
		}
		plan[i] = step
	}
	levelPlans.Store(opt, plan)
	return slices.Clone(plan), nil
}

// LevelNames returns the passes that run at optimization level opt, in
// plan order.
func LevelNames(opt int) []string {
	plan, err := Plan(opt)
	if err != nil {
		return nil
	}
	var out []string
	for _, s := range plan {
		if s.Enabled {
			out = append(out, s.Name)
		}
	}
	return out
}

// CheckNames returns the passes that still run at --opt=0.
func CheckNames() []string { return LevelNames(0) }

// Classification renders docs/reference/pass-classification.md: every inventory
// pass with the mechanism that implements it.
func Classification(specs []Spec) []byte {
	var b strings.Builder
	counts := map[Mechanism]int{}
	for _, s := range specs {
		counts[MechanismOf(s.Name)]++
	}
	b.WriteString("# Pass classification\n\n")
	b.WriteString("Generated by `go generate ./internal/passes` from `internal/passes/passes.json` (the pass\n")
	b.WriteString("tables of `docs/spec/implementation.md`, `docs/spec/specification.md` Appendix A) and the registry in\n")
	b.WriteString("`internal/passes/registry.go`. Do not edit.\n\n")
	fmt.Fprintf(&b, "Each of the %d passes is classified by what implements it on HILANG, which is also what the\n", len(specs))
	b.WriteString("manifest of every compilation records for it:\n\n")
	b.WriteString("| Mechanism | Passes | Manifest record |\n|---|---|---|\n")
	for _, row := range []struct {
		m    Mechanism
		desc string
	}{
		{Frontend, "`checked`: re-runs on CORE without changing it; identity relation"},
		{Core, "`transformed` (mid-end: output re-admitted by the kernel; `check-erasure`: output recomputed from the admitted input) or `checked`; mid-end rewrites but the in-place update (`inplace-update`, `fp2-inplace`) `declined` at `--opt=0`"},
		{Domain, "by class: transform `transformed` (output re-admitted by the kernel); check `checked`, or the compilation fails at the source span; artifact, report and analysis `domain` (identity relation; a report's fields go to the manifest's `domain_reports`); `declined` when the module has nothing for the pass"},
		{Backend, "certified from the claims of its backend stages' validation records, `unverified` when a stage has no proof, `declined` when no stage ran"},
		{None, "`declined: " + DeclineReason + "`, or the reason a pass cannot run on any supported target (below)"},
	} {
		fmt.Fprintf(&b, "| %s | %d | %s |\n", row.m, counts[row.m], row.desc)
	}
	b.WriteString("\n| Pass | § | Mechanism | Implementation |\n|---|---|---|---|\n")
	for _, s := range specs {
		where, _ := ImplementationFor(s.Name)
		if r := declineReasons[s.Name]; r != "" {
			where = "declined: " + r
		}
		if where == "" {
			where = "—"
		}
		fmt.Fprintf(&b, "| `%s` | %s | %s | %s |\n", s.Name, s.Section, MechanismOf(s.Name), where)
	}
	return []byte(b.String())
}
