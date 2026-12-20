package compiler

import (
	"bytes"
	"errors"
	"maps"
	"slices"
	"sync"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
	"hilang/internal/pkgs"
	"hilang/internal/syntax"
)

// Program is a source through the front end: parsed, elaborated and
// admitted by the kernel. Backend compiles it under any options whose
// front end — the source path, module path, packages, solver, strict and
// library settings — is the program's, sharing the work that depends on
// the front end alone: the solver cross-check, the entry and effect
// checks of native code and the mid end of each optimization level are
// computed once. Compile is Frontend followed by Backend; a Program
// serves any number of backends (targets, CPUs, emit modes, optimization
// levels, disabled stages) with the same outputs, one at a time.
type Program struct {
	front      config // the configuration the front end ran under
	sourcePath string
	source     hash.Hash
	loc        *locator

	surfaceHash, seal hash.Hash
	coreModule        ir.Module
	coreData          core.ModuleData
	semantics         map[string]any
	// coreDiagnostics are the kernel's warnings as diagnostic lines.
	coreDiagnostics []string
	obligations     int
	proofsErased    int

	// mu serializes the backends: they share ctx, the pass context
	// whose decoded modules are keyed by content.
	mu  sync.Mutex
	ctx *pass.Context
	// The work computed on the first backend that needs it.
	effects, entry *checked
	solver         *solverResult
	mids           map[int]midEnd
}

type checked struct{ err error }

type solverResult struct {
	diags []string
	err   error
}

type midEnd struct {
	run passRun
	err error
}

// Frontend runs the front end on src under opt.
func Frontend(src []byte, opt Options) (*Program, Report, error) {
	cfg, err := normalizeOptions(opt)
	if err != nil {
		var rep Report
		_, rep, err = fail(&rep, newLocator(opt.SourcePath, src, hash.Bytes(src)), "E.OPTIONS", err)
		return nil, rep, err
	}
	p, rep, err := frontend(src, cfg, opt)
	if err == nil {
		rep.Diagnostics = slices.Clone(p.coreDiagnostics)
		rep.Obligations, rep.ProofsErased = p.obligations, p.proofsErased
	}
	return p, rep, err
}

// ErrOtherFrontEnd is Backend's error for options whose front-end
// settings are not the program's.
var ErrOtherFrontEnd = errors.New("the options' front-end settings are not the program's")

// Backend compiles p according to opt, whose front-end settings must be
// p's (else ErrOtherFrontEnd). It returns what Compile with opt returns.
func (p *Program) Backend(opt Options) ([]byte, Report, error) {
	cfg, err := normalizeOptions(opt)
	if err == nil && (opt.SourcePath != p.sourcePath || !sameFrontEnd(cfg, p.front)) {
		err = ErrOtherFrontEnd
	}
	if err != nil {
		var rep Report
		return fail(&rep, p.loc, "E.OPTIONS", err)
	}
	return p.backend(cfg, opt)
}

// sameFrontEnd reports whether the front ends of a and b agree.
func sameFrontEnd(a, b config) bool {
	return a.solver == b.solver && a.strict == b.strict && a.library == b.library &&
		a.imports.Workspace == b.imports.Workspace && slices.Equal(a.imports.Dirs, b.imports.Dirs) &&
		maps.EqualFunc(a.imports.Packages, b.imports.Packages, func(x, y pkgs.Root) bool {
			return x.Dir == y.Dir && maps.EqualFunc(x.Files, y.Files, bytes.Equal)
		})
}

// frontend is Frontend under the normalized configuration cfg.
func frontend(src []byte, cfg config, opt Options) (*Program, Report, error) {
	var rep Report
	failed := func(loc *locator, code string, err error) (*Program, Report, error) {
		_, rep, err := fail(&rep, loc, code, err)
		return nil, rep, err
	}
	source := hash.Bytes(src)
	loc := newLocator(opt.SourcePath, src, source)
	file, err := syntax.Parse(src, source)
	if err != nil {
		return failed(loc, "E.SYNTAX", err)
	}
	surfaceHash, err := syntax.ContentHash(file)
	if err != nil {
		return failed(loc, "E.SYNTAX", err)
	}
	if err := cfg.imports.CheckSource(opt.SourcePath, src); err != nil {
		return failed(loc, "E.PACKAGES", err)
	}
	coreModule, err := core.ElaborateParsed(file, cfg.resolver(loc))
	if err != nil {
		if errors.As(err, new(*core.AdmissionError)) {
			return failed(loc, "E.CHECK", err)
		}
		return failed(loc, "E.ELABORATE", err)
	}
	ctx := &pass.Context{}
	coreData, err := ctx.CheckCore(coreModule)
	if err != nil {
		return failed(loc, "E.CHECK", err)
	}
	// A library's CORE carries its separate-compilation marks
	// (separate.go): every pass and the backend lower it from its exported
	// functions, and its manifest names the marked module.
	if cfg.library {
		coreData = markSeparate(coreData, true)
		coreModule.Data = core.Encode(coreData)
		coreModule.Hash = pass.Address(coreModule.Data)
	}
	p := &Program{
		front: cfg, sourcePath: opt.SourcePath, source: source, loc: loc,
		surfaceHash: surfaceHash, seal: coreData.InterfaceSeal(),
		coreModule: coreModule, coreData: coreData,
		semantics:   collectSemanticMetadata(coreData),
		obligations: len(coreData.Obligations), proofsErased: int(coreData.ProofsErased),
		ctx: ctx, mids: map[int]midEnd{},
	}
	for _, d := range coreData.Diagnostics {
		p.coreDiagnostics = append(p.coreDiagnostics, diagnosticLine("warning", "W.CORE", d.Message,
			loc.span(d.Span), fact("kernel-code", d.Code)))
	}
	return p, rep, nil
}

// effectsError is the failure to compile the program's handlers away.
func (p *Program) effectsError() error {
	if p.effects == nil {
		_, err := lowerEffectsFor(p.coreData)
		p.effects = &checked{err}
	}
	return p.effects.err
}

// entryError is the failure of the entry ABI to call the program's entry.
func (p *Program) entryError() error {
	if p.entry == nil {
		p.entry = &checked{checkEntry(p.coreData)}
	}
	return p.entry.err
}

// solverCheck is the cross-check of the obligations by the solvers.
func (p *Program) solverCheck() ([]string, error) {
	if p.solver == nil {
		diags, err := crossCheck(p.front.solver, p.front.strict, p.coreData)
		p.solver = &solverResult{diags, err}
	}
	return p.solver.diags, p.solver.err
}

// midEnd is the mid end at cfg's optimization level: the passes on CORE.
func (p *Program) midEnd(cfg config) (passRun, error) {
	m, ok := p.mids[cfg.opt]
	if !ok {
		m.run, m.err = runPasses(p.ctx, p.coreModule, cfg, p.loc)
		p.mids[cfg.opt] = m
	}
	return m.run, m.err
}
