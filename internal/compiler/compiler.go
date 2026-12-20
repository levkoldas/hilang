// Package compiler wires the deterministic HILANG compilation pipeline:
//
//	source -> syntax -> core -> ordered passes -> validation -> codegen
//
// Every stage is content-addressed. The artifact manifest carries the source
// hash, the compiler configuration digest, the ordered validation certificate
// chain and the translation-validation certificate, so identical inputs always
// produce byte-identical output.
package compiler

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unsafe"

	"hilang/internal/backend"
	"hilang/internal/cbor"
	"hilang/internal/cert"
	"hilang/internal/codegen"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
	"hilang/internal/passes"
	"hilang/internal/query"
	"hilang/pkg/manifest"
)

// Report is the structured summary of one compilation.
type Report struct {
	Obligations  int
	ProofsErased int
	// Passes counts what the passes did (transformed, checked, domain,
	// declined, unverified); the manifest records each one.
	Passes      PassSummary
	Diagnostics []string
	// QueriesComputed counts the backend queries this compilation computed
	// rather than found in its cache.
	QueriesComputed int
	// EGraphsReused counts the e-graphs the backend saturated on top of an
	// earlier version's saturated e-graph from the cache.
	EGraphsReused int
}

// Compile compiles src according to opt. It returns the emitted artifact and
// the report in the same deterministic order as the pipeline stages. It is
// Frontend followed by Backend.
func Compile(src []byte, opt Options) ([]byte, Report, error) {
	cfg, err := normalizeOptions(opt)
	if err != nil {
		var rep Report
		return fail(&rep, newLocator(opt.SourcePath, src, hash.Bytes(src)), "E.OPTIONS", err)
	}
	return compile(src, cfg, opt)
}

// compile is Compile under the normalized configuration cfg; opt supplies
// the source path and provenance.
func compile(src []byte, cfg config, opt Options) ([]byte, Report, error) {
	p, rep, err := frontend(src, cfg, opt)
	if err != nil {
		return nil, rep, err
	}
	return p.backend(cfg, opt)
}

// backend compiles p under the normalized configuration cfg, whose front
// end is p's; opt supplies the provenance.
func (p *Program) backend(cfg config, opt Options) ([]byte, Report, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	var rep Report
	source, surfaceHash, loc, coreModule, seal := p.source, p.surfaceHash, p.loc, p.coreModule, p.seal
	passContext := p.ctx
	// Native code has no handlers: they are compiled away first, and an
	// operation the entry performs that no handler handles is an error
	// (unless its effect is native: std::io's Io), reported before any
	// pass runs, as is an entry the entry ABI cannot call.
	nativeArtifact := cfg.emit == "elf" || cfg.emit == "obj" || cfg.emit == "asm" || cfg.emit == "llvm" || cfg.image != ""
	if nativeArtifact {
		if err := p.effectsError(); err != nil {
			return fail(&rep, loc, effectsCode(err), err)
		}
		if !cfg.library {
			if err := p.entryError(); err != nil {
				return fail(&rep, loc, "E.ENTRY", err)
			}
		}
	}
	semanticMetadata := p.semantics
	solverDiags, err := p.solverCheck()
	rep.Diagnostics = append(rep.Diagnostics, solverDiags...)
	if err != nil {
		return fail(&rep, loc, "E.SOLVER", err)
	}
	rep.Diagnostics = append(rep.Diagnostics, p.coreDiagnostics...)
	rep.Obligations, rep.ProofsErased = p.obligations, p.proofsErased

	store, err := query.NewStore(cfg.cacheDir)
	if err != nil {
		return fail(&rep, loc, "E.CACHE", err)
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	passContext.Query = engine
	run, err := p.midEnd(cfg)
	if err != nil {
		rep.Diagnostics = append(rep.Diagnostics, run.Diagnostics...)
		return fail(&rep, loc, "E.PASS", err)
	}

	// The mid end's entries are shared by every backend of p.
	entries := slices.Clip(run.Entries)
	var strategy *strategyBundle
	if cfg.llmStrategy {
		basis, err := manifest.ChainDigest(run.Entries)
		if err != nil {
			return fail(&rep, loc, "E.VALIDATION", err)
		}
		bundle, err := buildStrategy(cfg, source, basis)
		if err != nil {
			return fail(&rep, loc, "E.STRATEGY", err)
		}
		strategy = &bundle
		entries = append(entries, manifest.Entry{
			Pass:        "llm-strategy",
			Relation:    "validates",
			Before:      run.Module.Hash,
			After:       run.Module.Hash,
			Hash:        bundle.certificate.Hash(),
			Certificate: bundle.certificate,
		})
	}
	// Native code is generated from the registry's output module, and every
	// pass that runs inside the backend adds a certificate over its report.
	// Every target artifact (machine code, assembly, LLVM IR) comes from
	// the backend's optimized MIR; only --emit=check and the domain
	// artifacts stop before it.
	var native nativeCode
	if nativeArtifact {
		var code string
		native, code, err = emitNative(passContext, cfg, run.Module, engine)
		rep.QueriesComputed = engine.Computed()
		rep.EGraphsReused = native.report.EGraphsReused
		if err != nil {
			return fail(&rep, loc, code, err)
		}
		if native.certificates, native.validation, native.payloads, err = backendCertificates(run.Plan, &native.report, "", store); err != nil {
			return fail(&rep, loc, "E.VALIDATION", err)
		}
	} else {
		reason := fmt.Sprintf("the native backend does not run for --backend=%s --emit=%s", cfg.backend, cfg.emit)
		if native.certificates, _, _, err = backendCertificates(run.Plan, nil, reason, store); err != nil {
			return fail(&rep, loc, "E.VALIDATION", err)
		}
	}
	entries = append(entries, native.certificates...)
	rep.Passes = summarize(entries)
	if cfg.strict {
		if rep.Passes.Unverified > 0 {
			var which []string
			for i := range entries {
				if pass.Status(entries[i].Status) == pass.Unverified {
					which = append(which, entries[i].Pass+": "+entries[i].Reason)
				}
			}
			return fail(&rep, loc, "E.STRICT", fmt.Errorf("strict mode forbids unverified passes (%d unverified: %s)", rep.Passes.Unverified, strings.Join(which, "; ")))
		}
		// The domain passes' native compilations (checks of the real
		// lowering, artifacts built from it) count as the artifact's own.
		refused := run.RefusedChanges
		if nativeArtifact {
			refused += native.report.ChangesRefused
		}
		if refused > 0 {
			return fail(&rep, loc, "E.STRICT", fmt.Errorf("strict mode forbids refused optimization changes (%d refused), %d of them in domain passes' native compilations", refused, run.RefusedChanges))
		}
		if status, complete := machineValidation(cfg, &native.report); nativeArtifact && !complete {
			return fail(&rep, loc, "E.STRICT", fmt.Errorf("strict mode forbids machine code not proved equal to its MIR: %s", status))
		}
	}
	validation, err := aggregateCertificates(source, run.Start, run.Module.Hash, cfg.target, store.Get, entries)
	if err != nil {
		return fail(&rep, loc, "E.VALIDATION", err)
	}
	chain, reflHash := validation.chain, validation.digest
	evidence, err := manifest.PackValidation(manifest.Validation{
		Start: run.Start, Entries: entries,
		Backend: native.validation, Payloads: native.payloads,
		Modules: run.Modules, Core: coreModule.Data,
	})
	if err != nil {
		return fail(&rep, loc, "E.VALIDATION", err)
	}
	configHash := hash.From(cfg.digestData())
	fields := map[string]any{
		manifest.KeyVersion:               uint64(manifest.Version),
		manifest.KeySource:                source,
		"config":                          configHash,
		"surf":                            surfaceHash,
		manifest.KeyCore:                  coreModule.Hash,
		"interface":                       seal,
		manifest.KeyFinal:                 run.Module.Hash,
		manifest.KeyTarget:                cfg.target,
		"target_cpu":                      cfg.cpu.String(),
		"emit":                            cfg.emit,
		"opt":                             uint64(cfg.opt),
		"solver":                          cfg.solver,
		"freestanding":                    cfg.freestanding,
		"image":                           cfg.image,
		"pass_count":                      uint64(rep.Passes.Total()),
		"pass_transformed":                uint64(rep.Passes.Transformed),
		"pass_checked":                    uint64(rep.Passes.Checked),
		"pass_domain":                     uint64(rep.Passes.Domain),
		"pass_declined":                   uint64(rep.Passes.Declined),
		"pass_unverified":                 uint64(rep.Passes.Unverified),
		"pass_order":                      hash.From(run.Names),
		manifest.KeyCertificateChain:      chain,
		"certificates":                    validation.refl.SolverCertificates,
		"pass_diagnostics":                run.Diagnostics,
		"pass_diag_count":                 uint64(len(run.Diagnostics)),
		"domain_reports":                  run.Reports,
		"certificate_count":               uint64(len(validation.refl.SolverCertificates)),
		manifest.KeyTranslationValidation: reflHash,
		manifest.KeyValidation:            evidence,
		"obligations":                     uint64(rep.Obligations),
		"proofs_erased":                   uint64(rep.ProofsErased),
		"strategy":                        cfg.backend,
		"strategy_certificate":            hash.Hash{},
	}
	fields["semantics"] = semanticMetadata
	if opt.Provenance != nil {
		fields[manifest.KeyProvenance] = opt.Provenance
	}
	if strategy != nil {
		fields["strategy"] = strategy.name
		fields["strategy_certificate"] = strategy.certificate.Hash()
	}
	fields["backend"] = cfg.backend
	if nativeArtifact {
		fields["machine_validation"], _ = machineValidation(cfg, &native.report)
	}
	grades := map[string]any{
		"cost_bound": 0, "stack_bound": 0, "footprint_bound": 0,
		"energy_bound": 0, "bandwidth_bound": 0, "latency_bound": 0,
		"reliability_bound": 0, "size_bound": 0, "zero_copy": true,
		"safety_checks": 0, "no_gc_rc": true,
	}
	fields["grades"] = grades

	if nativeArtifact {
		backendReport := native.report
		fields["closures"] = uint64(native.closures)
		fields["backend_report"] = backendReport
		grades["cost_bound"] = backendReport.InstructionsOut
		grades["stack_bound"] = backendReport.StackBytes
		grades["footprint_bound"] = backendReport.StackBytes + backendReport.Spills*8
		grades["energy_bound"] = backendReport.InstructionsOut
		grades["bandwidth_bound"] = backendReport.Spills * 8
		grades["latency_bound"] = backendReport.InstructionsOut
		grades["size_bound"] = native.size()
		grades["zero_copy"] = backendReport.Spills == 0
		rep.Diagnostics = append(rep.Diagnostics, infoLine("I.BACKEND",
			"custom semantic backend",
			fact("target", string(native.target)),
			fact("instructions", strconv.Itoa(backendReport.InstructionsOut)),
			fact("constants_folded", strconv.Itoa(backendReport.ConstantsFolded)),
			fact("branches_folded", strconv.Itoa(backendReport.BranchesFolded)),
			fact("registers", strconv.Itoa(backendReport.RegistersUsed)),
			fact("spills", strconv.Itoa(backendReport.Spills)),
			fact("stack_bytes", strconv.Itoa(backendReport.StackBytes)),
			fact("blocks_reordered", strconv.Itoa(backendReport.BlocksReordered)),
			fact("evidence_slots", strconv.Itoa(backendReport.EvidenceSlots)),
			fact("functions_inlined", strconv.Itoa(backendReport.FunctionsInlined)),
			fact("tail_calls_eliminated", strconv.Itoa(backendReport.TailCallsEliminated)),
			fact("loop_invariants_hoisted", strconv.Itoa(backendReport.LoopInvariantsHoisted)),
			fact("loops_created", strconv.Itoa(backendReport.LoopsCreated)),
			fact("moves_coalesced", strconv.Itoa(backendReport.MovesCoalesced)),
			fact("superopt_rewrites", strconv.Itoa(backendReport.SuperoptRewrites)),
			fact("validation", backendReport.ValidationHash),
			fact("machine_proved", strings.Join(backendReport.MachineProved, ",")),
			fact("machine_decoded", machineDecodedNames(&backendReport))))
		if cfg.profileGenerate || cfg.profileUse != nil {
			rep.Diagnostics = append(rep.Diagnostics, infoLine("I.PROFILE",
				"profile-guided compilation",
				fact("counters", strconv.Itoa(backendReport.ProfileCounters)),
				fact("cold_blocks", strconv.Itoa(backendReport.ProfileColdBlocks)),
				fact("hot_blocks", strconv.Itoa(backendReport.ProfileHotBlocks))))
		}
	}
	out, code, err := emitArtifact(passContext, cfg, run.Module, native, fields, loc)
	if err != nil {
		return fail(&rep, loc, code, err)
	}

	if strategy != nil {
		rep.Diagnostics = append(rep.Diagnostics, infoLine("I.LLM_STRATEGY",
			"kernel-validated strategy proposal admitted",
			fact("strategy", strategy.name),
			fact("proposal", strategy.proposal.Hash.String()),
			fact("certificate", strategy.certificate.Hash().String())))
	}
	if cfg.explain {
		// This digest uses historical struct order, not the map order
		// used by the note in the artifact.
		manifestHash := hash.From(fields)
		rep.Diagnostics = append(rep.Diagnostics, explanation(cfg, surfaceHash, coreModule, run, rep.Passes, source,
			rep.Obligations, rep.ProofsErased, configHash, chain, reflHash, manifestHash, out))
	}
	return out, rep, nil
}

// nativeCode is the backend's output for one compilation: the object of
// the custom backend's encoders, or (--backend=llvm) the optimized MIR the
// LLVM IR emitter translates.
type nativeCode struct {
	target backend.Target
	object *backend.Object
	mir    *backend.Module
	// llvmObject is llc's object of mir under --backend=llvm (emit elf or
	// obj), validated by backend.ValidateLLVMObject.
	llvmObject   []byte
	report       backend.Report
	closures     int
	certificates []manifest.Entry
	// validation is each backend certificate's sealed validation
	// certificate; payloads are the proofs its claims address.
	validation []cert.ReflCert
	payloads   [][]byte
	// arena is a freestanding program's arena in bytes (arenaFor).
	arena uint64
}

// emitNative generates machine code from m, the module the pass registry
// produced (artifact and pass-marker fields are not part of CORE and are
// ignored by the decoder). On failure it returns the diagnostic code.
func emitNative(ctx *pass.Context, cfg config, m ir.Module, engine *query.Engine) (nativeCode, string, error) {
	var out nativeCode
	target, err := backend.ParseTarget(cfg.target)
	if err != nil {
		return out, "E.TARGET", err
	}
	md, err := ctx.DecodeCore(m.Data)
	if err != nil {
		return out, "E.CORE", err
	}
	// Capabilities authorize; they have no runtime value.
	md = core.EraseCapabilities(md)
	if cfg.separate && !cfg.library {
		md = markSeparate(md, false)
	}
	lowered, err := lowerEffectsFor(md)
	if err != nil {
		return out, effectsCode(err), err
	}
	constants := lowerConstants(lowered)
	out.target = target
	if cfg.freestanding {
		out.arena = arenaFor(cfg, md)
	}
	profile := backend.Profiling{Instrument: cfg.profileGenerate, Counts: cfg.profileUse}
	o := backend.Options{Target: target, CPU: cfg.cpu, Constants: constants, Opt: cfg.opt, Profile: profile, Freestanding: cfg.freestanding, CRuntime: len(cfg.link) > 0, DisableStages: cfg.disableStages}
	coreHash := hash.Bytes(core.Encode(md))
	backend.PersistProofs()
	if cfg.backend == "llvm" || cfg.emit == "llvm" {
		out.mir, out.report, err = backend.Lower(md, coreHash, o, engine)
	} else {
		out.object, out.report, err = backend.Emit(md, coreHash, o, engine)
	}
	if err != nil {
		return out, "E.BACKEND", err
	}
	if err := backend.SaveProofs(); err != nil {
		return out, "E.CACHE", err
	}
	if out.mir != nil && (cfg.emit == "elf" || cfg.emit == "obj") && cfg.image == "" {
		// --backend=llvm: llc's object is lifted and proved equal to the
		// MIR before the manifest records how far it is, then linked as
		// it is (emitLLVM).
		ir, err := codegen.LLVM(out.mir, cfg.target, nil)
		if err != nil {
			return out, "E.CODEGEN", err
		}
		if out.llvmObject, err = codegen.LLVMObject(ir, cfg.target); err != nil {
			return out, "E.CODEGEN", err
		}
		if err := backend.ValidateLLVMObject(out.mir, out.llvmObject, codegen.LLVMSymbols(out.mir), &out.report); err != nil {
			return out, "E.VALIDATION", err
		}
	}
	out.closures = out.report.Closures
	return out, "", nil
}

// effectsCode is the diagnostic code of a failure to lower effects.
func effectsCode(err error) string {
	var unhandled *core.UnhandledError
	if errors.As(err, &unhandled) {
		return "E.UNHANDLED"
	}
	return "E.EFFECTS"
}

// backendCertificates records every backend pass of the plan from the
// validation records of its stages in r (nil when the native backend did
// not run, for notRun). A pass is declined when it is disabled at this
// level, the backend did not run, or its stages left no record; it is
// unverified when a stage's record is Unverified (a lowering no prover
// proves); otherwise its claims are re-checked into a ReflCert (proof
// payloads go to store) and its certificate binds the pass to the
// records' addresses and that ReflCert. A changed record without a claim,
// or a claim that fails its re-check, fails the compilation.
func backendCertificates(plan []passes.Step, r *backend.Report, notRun string, store *query.Store) ([]manifest.Entry, []cert.ReflCert, [][]byte, error) {
	var (
		out      []manifest.Entry
		refls    []cert.ReflCert
		payloads [][]byte
	)
	var stored []bool
	if r != nil {
		stored = make([]bool, len(r.Validation))
	}
	embedded := make(map[hash.Hash]bool)
	// Records share payloads (every build record claims the one build
	// payload), immutable while this runs: the bytes at one address and
	// length are stored, and digested, once.
	type payloadRef struct {
		data *byte
		n    int
	}
	digests := make(map[payloadRef]hash.Hash)
	checkers := backend.ClaimCheckers()
	wire := cbor.BorrowEncoder(0)
	defer cbor.ReleaseEncoder(wire)
	var befores, afters []hash.Hash
	var claims []cert.Claim
	for _, step := range plan {
		name := step.Name
		if passes.MechanismOf(name) != passes.Backend {
			continue
		}
		stages := passes.BackendStages(name)
		switch {
		case !step.Enabled:
			out = append(out, declinedEntry(name, step.Reason, hash.Hash{}, hash.Hash{}))
			continue
		case r == nil:
			out = append(out, declinedEntry(name, notRun, hash.Hash{}, hash.Hash{}))
			continue
		}
		befores, afters, claims = befores[:0], afters[:0], claims[:0]
		changed := false
		var unvalidated []string
		for j := range r.Validation {
			v := &r.Validation[j]
			if !slices.Contains(stages, v.Pass) {
				continue
			}
			befores = append(befores, v.Before)
			afters = append(afters, v.After)
			changed = changed || v.Before != v.After
			if v.Unverified != "" {
				if note := v.Pass + " " + v.Unverified; !slices.Contains(unvalidated, note) {
					unvalidated = append(unvalidated, note)
				}
			} else if v.Before != v.After && len(v.Claims) == 0 {
				return nil, nil, nil, fmt.Errorf("backend pass %s: stage %s changed %s without a claim: %w", name, v.Pass, v.Function, cert.ErrNotProof)
			}
			claims = append(claims, v.Claims...)
			// Several passes use the same immutable validation record.
			// Check every record's payloads once, not once per pass or
			// once per claimed digest (which could hide a bad payload).
			if stored[j] {
				continue
			}
			for i, p := range v.Proofs {
				if p == nil {
					continue
				}
				ref := payloadRef{unsafe.SliceData(p), len(p)}
				h, ok := digests[ref]
				if !ok {
					var err error
					if h, err = store.Put(p); err != nil {
						return nil, nil, nil, fmt.Errorf("backend pass %s: proof store: %w", name, err)
					}
					digests[ref] = h
				}
				if h != v.Claims[i].Proof {
					return nil, nil, nil, fmt.Errorf("backend pass %s: proof payload does not match its claim", name)
				}
				if !embedded[h] {
					embedded[h] = true
					payloads = append(payloads, p)
				}
			}
			stored[j] = true
		}
		before, after := hashDigestList(wire, befores), hashDigestList(wire, afters)
		switch {
		case len(befores) == 0:
			out = append(out, declinedEntry(name, "backend stage "+strings.Join(stages, "/")+" made no record for this module", hash.Hash{}, hash.Hash{}))
			continue
		case len(unvalidated) > 0:
			e := manifest.Entry{Pass: name, Status: string(pass.Unverified), Before: before, After: after,
				Reason: "backend stage " + strings.Join(unvalidated, "; ")}
			e.Hash = e.Certificate.Hash()
			out = append(out, e)
			continue
		}
		refl := cert.ReflCert{Version: 1, Pass: name, Claims: slices.Clone(claims), BeforeIR: before, AfterIR: after}
		digest, err := refl.SealStored(store, checkers)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("backend pass %s: %w", name, err)
		}
		status := pass.Checked
		if changed {
			status = pass.Transformed
		}
		cv := pass.CertifyAddresses(name, pass.BackendValidated, before, after, digest)
		refls = append(refls, refl)
		out = append(out, manifest.Entry{
			Pass: name, Status: string(status), Relation: string(pass.BackendValidated),
			Before: before, After: after, Artifact: digest, Hash: cv.Hash(), Certificate: cv,
		})
	}
	return out, refls, payloads, nil
}

func hashDigestList(wire *cbor.Encoder, values []hash.Hash) hash.Hash {
	*wire = slices.Grow((*wire)[:0], 9+(2+len(hash.Hash{}))*len(values))
	wire.Array(len(values))
	for i := range values {
		wire.ByteString(values[i][:])
	}
	return hash.Bytes(*wire)
}

func explanation(cfg config, surfaceHash hash.Hash, coreModule ir.Module, run passRun, summary PassSummary, source hash.Hash,
	obligations, proofsErased int, configHash, chain, reflHash, manifestHash hash.Hash, out []byte) string {
	facts := []jsonFact{
		fact("source", source.String()),
		fact("config", configHash.String()),
		fact("target", cfg.target),
		fact("emit", cfg.emit),
		fact("opt", strconv.Itoa(cfg.opt)),
		fact("solver", cfg.solver),
		fact("freestanding", strconv.FormatBool(cfg.freestanding)),
		fact("image", cfg.image),
		fact("modules", surfaceHash.String()+" "+coreModule.Hash.String()+" "+run.Module.Hash.String()),
		fact("passes", summary.String()),
		fact("obligations", strconv.Itoa(obligations)),
		fact("proofs_erased", strconv.Itoa(proofsErased)),
		fact("certificate_chain", chain.String()),
		fact("translation_validation", reflHash.String()),
		fact("manifest", manifestHash.String()),
		fact("output_bytes", strconv.Itoa(len(out))),
	}
	for _, name := range run.Names {
		if text, ok := passes.Explain(name); ok {
			facts = append(facts, fact("pass:"+name, text))
		}
	}
	return infoLine("I.EXPLAIN", "deterministic compilation decisions", facts...)
}

// fail records err as the compilation's error diagnostic, located at its
// source span when err is a syntax or kernel error.
func fail(rep *Report, loc *locator, code string, err error) ([]byte, Report, error) {
	if lines := loc.syntaxErrors(code, err); len(lines) > 0 {
		rep.Diagnostics = append(rep.Diagnostics, lines...)
		return nil, *rep, fmt.Errorf("%s: %w", code, err)
	}
	span, message, facts, ok := loc.errorSpan(err)
	if !ok {
		message = err.Error()
	}
	rep.Diagnostics = append(rep.Diagnostics, diagnosticLine("error", code, message, span, facts...))
	return nil, *rep, fmt.Errorf("%s: %w", code, err)
}
