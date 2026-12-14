// Package native compiles a module's CORE with the custom backend for the
// domain passes that read machine code: the scheduling, linking and
// speculation passes (combsched, link, checks) see exactly the MIR,
// objects and images hic produces for x86-64 at the baseline CPU.
package native

import (
	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// Options are the backend options of an x86-64 build at the baseline CPU
// and optimization level opt.
func Options(opt int) (backend.Options, error) {
	cpu, err := backend.ParseCPU(backend.X86_64, "x86-64", nil)
	if err != nil {
		return backend.Options{}, err
	}
	return backend.Options{Target: backend.X86_64, CPU: cpu, Opt: opt}, nil
}

// Engine is a fresh in-memory query engine with the backend's queries.
func Engine() (*query.Engine, error) {
	store, err := query.NewStore("")
	if err != nil {
		return nil, err
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	return engine, nil
}

// Lower is the optimized SSA MIR of md (backend.Lower).
func Lower(md *core.ModuleData, opt int) (*backend.Module, backend.Report, error) {
	o, err := Options(opt)
	if err != nil {
		return nil, backend.Report{}, err
	}
	engine, err := Engine()
	if err != nil {
		return nil, backend.Report{}, err
	}
	return backend.Lower(*md, hash.Bytes(core.Encode(*md)), o, engine)
}

// Emit is the relocatable object of md (backend.Emit).
func Emit(md *core.ModuleData, opt int) (*backend.Object, backend.Report, error) {
	o, err := Options(opt)
	if err != nil {
		return nil, backend.Report{}, err
	}
	engine, err := Engine()
	if err != nil {
		return nil, backend.Report{}, err
	}
	return backend.Emit(*md, hash.Bytes(core.Encode(*md)), o, engine)
}

// Regions are the list scheduler's regions of md (backend.SchedulingRegions).
func Regions(md *core.ModuleData, opt int) ([]backend.SchedRegion, error) {
	o, err := Options(opt)
	if err != nil {
		return nil, err
	}
	engine, err := Engine()
	if err != nil {
		return nil, err
	}
	return backend.SchedulingRegions(*md, o, engine)
}
