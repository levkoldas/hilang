package codegen

import (
	"encoding/binary"
	"fmt"
	"sort"

	"hilang/internal/backend"
	"hilang/internal/link"
)

// DWARF call frame instructions.
const (
	cfaAdvanceLoc   = 0x40
	cfaOffset       = 0x80
	cfaOffsetExt    = 0x05
	cfaAdvanceLoc1  = 0x02
	cfaAdvanceLoc2  = 0x03
	cfaAdvanceLoc4  = 0x04
	cfaUndefined    = 0x07
	cfaSameValue    = 0x08
	cfaRegister     = 0x09
	cfaRemember     = 0x0a
	cfaRestoreState = 0x0b
	cfaDefCFA       = 0x0c
	cfaDefCFAOffset = 0x0e
)

// frameABI is the call frame convention of a machine: the code alignment
// factor, the return address column, the stack pointer, and the CFA at a
// function's first instruction.
type frameABI struct {
	codeAlign uint64
	ra, sp    uint64
	cfaOffset uint64 // CFA = sp + cfaOffset at entry
	raSaved   bool   // the return address is on the stack at CFA-8
}

func frameABIOf(machine uint16) frameABI {
	switch machine {
	case link.EMAArch64:
		return frameABI{codeAlign: 4, ra: 30, sp: 31}
	case link.EMRISCV:
		return frameABI{codeAlign: 1, ra: 1, sp: 2}
	default:
		return frameABI{codeAlign: 1, ra: 16, sp: 7, cfaOffset: 8, raSaved: true}
	}
}

func appendULEB(b []byte, v uint64) []byte {
	for {
		c := byte(v & 0x7f)
		v >>= 7
		if v != 0 {
			b = append(b, c|0x80)
			continue
		}
		return append(b, c)
	}
}

func appendSLEB(b []byte, v int64) []byte {
	for {
		c := byte(v & 0x7f)
		v >>= 7
		if v == 0 && c&0x40 == 0 || v == -1 && c&0x40 != 0 {
			return append(b, c)
		}
		b = append(b, c|0x80)
	}
}

// addEhFrame writes .eh_frame: one CIE and an FDE for every function
// whose frame the encoder described (FuncDebug.CFI), with the CFA rule at
// every instruction boundary where it changes. The entry function's FDE
// marks the return address undefined: it is the outermost frame. The
// linker ends the merged section with the terminator.
func addEhFrame(t *target, o *link.Object, text int, obj *backend.Object) error {
	if len(obj.Debug) == 0 {
		return nil
	}
	abi := frameABIOf(t.machine)
	le := binary.LittleEndian
	cie := []byte{0, 0, 0, 0, 0, 0, 0, 0, 1, 'z', 'R', 0}
	cie = appendULEB(cie, abi.codeAlign)
	cie = appendSLEB(cie, -8)
	cie = appendULEB(cie, abi.ra)
	cie = append(cie, 1, 0x1b) // augmentation data: FDE pointers are pcrel sdata4
	cie = append(cie, cfaDefCFA)
	cie = appendULEB(cie, abi.sp)
	cie = appendULEB(cie, abi.cfaOffset)
	if abi.raSaved {
		cie = append(cie, cfaOffset|byte(abi.ra))
		cie = appendULEB(cie, 1)
	}
	for len(cie)%8 != 0 {
		cie = append(cie, 0) // DW_CFA_nop
	}
	le.PutUint32(cie, uint32(len(cie)-4))
	frame := cie
	var relocs []link.Reloc
	textSym := o.SectionSymbol(text)
	byName := map[string]backend.FuncMap{}
	for _, f := range obj.Funcs {
		byName[f.Name] = f
	}
	for _, d := range obj.Debug {
		f, ok := byName[d.Name]
		if !ok {
			return fmt.Errorf("codegen: debug information for unknown function %q", d.Name)
		}
		start := len(frame)
		fde := le.AppendUint32(nil, 0)              // length
		fde = le.AppendUint32(fde, uint32(start+4)) // CIE pointer: back to offset 0
		relocs = append(relocs, link.Reloc{Offset: uint64(start + 8), Type: link.RelocPC32(t.machine), Symbol: textSym, Addend: int64(f.Start)})
		fde = le.AppendUint32(fde, 0) // pc_begin
		fde = le.AppendUint32(fde, uint32(f.End-f.Start))
		fde = append(fde, 0) // no augmentation data
		if d.Outermost {
			fde = append(fde, cfaUndefined)
			fde = appendULEB(fde, abi.ra)
		}
		rows := append([]backend.CFIRow(nil), d.CFI...)
		sort.SliceStable(rows, func(i, j int) bool { return rows[i].Offset < rows[j].Offset })
		loc := uint64(f.Start)
		for _, r := range rows {
			if uint64(r.Offset) < loc {
				return fmt.Errorf("codegen: %s: frame row at %#x before %#x", d.Name, r.Offset, loc)
			}
			delta := (uint64(r.Offset) - loc) / abi.codeAlign
			switch {
			case delta == 0:
			case delta < 0x40:
				fde = append(fde, cfaAdvanceLoc|byte(delta))
			case delta <= 0xff:
				fde = append(fde, cfaAdvanceLoc1, byte(delta))
			case delta <= 0xffff:
				fde = le.AppendUint16(append(fde, cfaAdvanceLoc2), uint16(delta))
			default:
				fde = le.AppendUint32(append(fde, cfaAdvanceLoc4), uint32(delta))
			}
			loc = uint64(r.Offset)
			switch r.Op {
			case backend.CFIDefCFAOffset:
				fde = appendULEB(append(fde, cfaDefCFAOffset), uint64(r.Value))
			case backend.CFIOffset:
				if r.Value%8 != 0 || r.Value > 0 || r.Reg < 0 {
					return fmt.Errorf("codegen: %s: register %d saved at CFA%+d", d.Name, r.Reg, r.Value)
				}
				if r.Reg < 64 {
					fde = append(fde, cfaOffset|byte(r.Reg))
				} else {
					// AArch64 d8–d15 are DWARF registers 72–79.
					fde = appendULEB(append(fde, cfaOffsetExt), uint64(r.Reg))
				}
				fde = appendULEB(fde, uint64(-r.Value/8))
			case backend.CFIRemember:
				fde = append(fde, cfaRemember)
			case backend.CFIRestoreState:
				fde = append(fde, cfaRestoreState)
			case backend.CFIRegister:
				fde = appendULEB(appendULEB(append(fde, cfaRegister), uint64(r.Reg)), uint64(r.Value))
			case backend.CFISameValue:
				fde = appendULEB(append(fde, cfaSameValue), uint64(r.Reg))
			default:
				return fmt.Errorf("codegen: %s: unknown frame instruction %d", d.Name, r.Op)
			}
		}
		for len(fde)%8 != 0 {
			fde = append(fde, 0)
		}
		le.PutUint32(fde, uint32(len(fde)-4))
		frame = append(frame, fde...)
	}
	sec := o.AddSection(&link.Section{Name: ".eh_frame", Type: link.SHTProgBits, Flags: link.SHFAlloc, Data: frame, Align: 8})
	o.Sections[sec].Relocs = relocs
	return nil
}
