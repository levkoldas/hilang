package backend

// riscvPatchData is a constant's address: an auipc + addi pair the module
// encoder leaves to the linker as PCREL_HI20 and PCREL_LO12_I.
const riscvPatchData riscvPatchKind = 100

// dataAddr emits dst = &Target as auipc rd, %pcrel_hi(sym); addi rd, rd,
// %pcrel_lo(the auipc). A spilled destination is built in t0.
func (e *riscvEncoder) dataAddr(inst Inst) error {
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	e.emitAddress(rd, inst.Target)
	return e.store(dst, rd, riscvT1)
}

// emitAddress emits rd = &sym as auipc rd, %pcrel_hi(sym); addi rd, rd,
// %pcrel_lo(the auipc).
func (e *riscvEncoder) emitAddress(rd int, sym string) {
	at := len(e.code)
	e.emitWord(riscvUType(0, uint32(rd), riscvOpAUIPC))
	e.emitWord(riscvIType(0, uint32(rd), riscvF3ADD, uint32(rd), riscvOpOpImm))
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchData, at: at, target: sym})
}

// riscvModuleRelocs turns a patch the module cannot resolve into
// relocations: a constant's or another object's function's address, or
// a call into another object.
func riscvModuleRelocs(m *Module, fm *FuncMap, p riscvPatch, at int) ([]Reloc, bool) {
	switch p.kind {
	case riscvPatchFunc:
		return riscvFuncReloc(m, fm, p, at)
	case riscvPatchData:
		if !m.linkData(p.target) {
			return nil, false
		}
		if fm.Data == nil {
			fm.Data = map[int]string{}
		}
		fm.Data[at] = p.target
		return []Reloc{
			{Offset: at, Kind: RelocRVPCRelHi20, Symbol: p.target},
			{Offset: at + 4, Kind: RelocRVPCRelLo12I, Symbol: PairLabel(at)},
		}, true
	case riscvPatchPCRel:
		sig, ok := m.External[p.target]
		if !ok {
			return nil, false
		}
		if fm.Calls == nil {
			fm.Calls = map[int]ExternCall{}
		}
		fm.Calls[at] = ExternCall{Symbol: p.target, Sig: sig}
		return []Reloc{{Offset: at, Kind: RelocRVCallPLT, Symbol: sig.linkSymbol(p.target)}}, true
	}
	return nil, false
}
