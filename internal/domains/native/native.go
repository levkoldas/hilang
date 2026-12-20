// Package native compiles a module's CORE with the custom backend for the
// domain passes that read machine code: the scheduling, linking and
// speculation passes (combsched, link, checks) see exactly the MIR,
// objects and images hic produces for x86-64 at the baseline CPU.
package native

import (
	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/domains"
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

// Lower is the optimized SSA MIR of md (backend.Lower), a module v's
// derives from; the optimization changes the backend refused are noted on
// v (domains.View.NoteRefused).
func Lower(v *domains.View, md *core.ModuleData, opt int) (*backend.Module, error) {
	o, err := Options(opt)
	if err != nil {
		return nil, err
	}
	engine, err := Engine()
	if err != nil {
		return nil, err
	}
	m, rep, err := backend.Lower(*md, hash.Bytes(core.Encode(*md)), o, engine)
	v.NoteRefused(rep.ChangesRefused)
	return m, err
}

// Emit is the relocatable object of md (backend.Emit), noting refused
// changes on v as Lower does.
func Emit(v *domains.View, md *core.ModuleData, opt int) (*backend.Object, error) {
	o, err := Options(opt)
	if err != nil {
		return nil, err
	}
	engine, err := Engine()
	if err != nil {
		return nil, err
	}
	obj, rep, err := backend.Emit(*md, hash.Bytes(core.Encode(*md)), o, engine)
	v.NoteRefused(rep.ChangesRefused)
	return obj, err
}

// Regions are the list scheduler's regions of v's module
// (backend.SchedulingRegions), noting refused changes on v as Lower does.
func Regions(v *domains.View, opt int) ([]backend.SchedRegion, error) {
	o, err := Options(opt)
	if err != nil {
		return nil, err
	}
	engine, err := Engine()
	if err != nil {
		return nil, err
	}
	rs, rep, err := backend.SchedulingRegions(*v.Data, o, engine)
	v.NoteRefused(rep.ChangesRefused)
	return rs, err
}
