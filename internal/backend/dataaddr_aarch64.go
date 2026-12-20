package backend

// Patch kinds of a constant's address: the adrp and the add after it,
// which the module encoder leaves to the linker as relocations.
const (
	armPatchDataPage armPatchKind = iota + 100 // R_AARCH64_ADR_PREL_PG_HI21
	armPatchDataLo12                           // R_AARCH64_ADD_ABS_LO12_NC
)

// dataAddr emits dst = &Target as adrp rd, sym; add rd, rd, :lo12:sym.
func (e *armEncoder) dataAddr(inst Inst, dst armOperand) error {
	rd, err := e.destination(dst)
	if err != nil {
		return err
	}
	e.emitAddress(rd, inst.Target)
	return e.finish(dst, rd)
}

// emitAddress emits rd = &sym as adrp rd, sym; add rd, rd, :lo12:sym.
func (e *armEncoder) emitAddress(rd int, sym string) {
	e.patches = append(e.patches, armPatch{at: len(e.code), target: sym, kind: armPatchDataPage})
	e.emitWord(0x90000000 | uint32(rd))
	e.patches = append(e.patches, armPatch{at: len(e.code), target: sym, kind: armPatchDataLo12})
	e.emitWord(0x91000000 | uint32(rd)<<5 | uint32(rd))
}

// armModuleReloc turns a patch the module cannot resolve into a
// relocation: a constant's or function's address, or a call into another
// object.
func armModuleReloc(m *Module, fm *FuncMap, p armPatch, at int) (Reloc, bool) {
	switch p.kind {
	case armPatchDataPage, armPatchDataLo12:
		if !m.linkData(p.target) {
			return Reloc{}, false
		}
		kind := RelocA64AdrPage
		if p.kind == armPatchDataLo12 {
			kind = RelocA64AddLo12
		} else {
			if fm.Data == nil {
				fm.Data = map[int]string{}
			}
			fm.Data[at] = p.target
		}
		return Reloc{Offset: at, Kind: kind, Symbol: p.target}, true
	case armPatchFuncPage, armPatchFuncLo12:
		kind, sym := RelocA64AdrPage, p.target
		if sig, ok := m.External[p.target]; ok {
			sym = sig.linkSymbol(p.target)
		}
		if p.kind == armPatchFuncLo12 {
			kind = RelocA64AddLo12
		} else {
			if fm.Funcs == nil {
				fm.Funcs = map[int]string{}
			}
			fm.Funcs[at] = p.target
		}
		return Reloc{Offset: at, Kind: kind, Symbol: sym}, true
	case armPatchBranch26:
		sig, ok := m.External[p.target]
		if !ok {
			return Reloc{}, false
		}
		if fm.Calls == nil {
			fm.Calls = map[int]ExternCall{}
		}
		fm.Calls[at] = ExternCall{Symbol: p.target, Sig: sig}
		return Reloc{Offset: at, Kind: RelocA64Call26, Symbol: sig.linkSymbol(p.target)}, true
	}
	return Reloc{}, false
}
