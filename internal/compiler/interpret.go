package compiler

import (
	"errors"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/pass"
	"hilang/internal/query"
	"hilang/internal/syntax"
)

// Interpret checks src like Compile and runs its entry under the backend's
// reference interpreter for at most fuel steps, instead of emitting code;
// args are the values of its command-line arguments, which the program
// sees in decimal.
// The entry runs in full: it is not replaced by a compile-time constant.
// onCall observes every backend function call (see backend.Interpret).
func Interpret(src []byte, opt Options, args []uint64, fuel int, onCall func(fn string, depth int, args []uint64) error) (backend.Interpretation, Report, error) {
	var rep Report
	source := hash.Bytes(src)
	loc := newLocator(opt.SourcePath, src, source)
	failed := func(code string, err error) (backend.Interpretation, Report, error) {
		_, r, err := fail(&rep, loc, code, err)
		return backend.Interpretation{}, r, err
	}
	cfg, err := normalizeOptions(opt)
	if err != nil {
		return failed("E.OPTIONS", err)
	}
	target, err := backend.ParseTarget(cfg.target)
	if err != nil {
		return failed("E.TARGET", err)
	}
	file, err := syntax.Parse(src, source)
	if err != nil {
		return failed("E.SYNTAX", err)
	}
	coreModule, err := core.ElaborateParsed(file, cfg.resolver(loc))
	if err != nil {
		if errors.As(err, new(*core.AdmissionError)) {
			return failed("E.CHECK", err)
		}
		return failed("E.ELABORATE", err)
	}
	ctx := &pass.Context{}
	if _, err := ctx.CheckCore(coreModule); err != nil {
		return failed("E.CHECK", err)
	}
	store, err := query.NewStore(cfg.cacheDir)
	if err != nil {
		return failed("E.CACHE", err)
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	ctx.Query = engine
	run, err := runPasses(ctx, coreModule, cfg, loc)
	if err != nil {
		rep.Diagnostics = append(rep.Diagnostics, run.Diagnostics...)
		return failed("E.PASS", err)
	}
	md, err := ctx.DecodeCore(run.Module.Data)
	if err != nil {
		return failed("E.CORE", err)
	}
	if _, err := lowerEffectsFor(md); err != nil {
		return failed(effectsCode(err), err)
	}
	if err := checkEntry(md); err != nil {
		return failed("E.ENTRY", err)
	}
	m, err := backend.Build(md, target, cfg.cpu, nil)
	if err != nil {
		return failed("E.BACKEND", err)
	}
	res, err := backend.Interpret(m, args, fuel, onCall)
	if err != nil {
		return failed("E.INTERPRET", err)
	}
	return res, rep, nil
}
