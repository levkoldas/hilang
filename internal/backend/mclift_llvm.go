package backend

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"golang.org/x/arch/arm64/arm64asm"
	"golang.org/x/arch/x86/x86asm"

	"hilang/internal/hash"
	"hilang/internal/vg"
)

// Translation validation of --backend=llvm (implementation.md §4.6): llc
// compiles the IR of the optimized MIR (codegen.LLVM) into a relocatable
// object, and each function's code in it is lifted back into MIR over
// the machine's locations (mclift_llvm_x86.go) and its value graph proved
// equal to the graph of the MIR the IR was emitted from, before register
// allocation, by vg. The runtime the IR calls (llvm_runtime.go) is
// checked instruction by instruction; its helpers are the MIR operations
// they implement.

// llvmObject is an llc relocatable object laid out for lifting: each
// allocated section at its own address, its relocations applied, so a
// decoded instruction's branch targets and RIP-relative operands are the
// addresses of what they name.
type llvmObject struct {
	sections []llvmSection
	syms     []llvmSym
	byName   map[string]int
}

type llvmSection struct {
	name       string
	addr, size uint64
	data       []byte // relocated contents; nil for SHT_NOBITS
	exec       bool
	write      bool
}

type llvmSym struct {
	name       string
	addr, size uint64
	sec        int // index into sections
	fn         bool
	object     bool
}

// llvmSectionSpan separates the sections' addresses: every PC-relative
// displacement between them fits in 32 bits.
const llvmSectionSpan = 1 << 24

// loadLLVMObject reads obj, an ELF64 relocatable object for machine.
func loadLLVMObject(obj []byte, machine elf.Machine) (*llvmObject, error) {
	f, err := elf.NewFile(bytes.NewReader(obj))
	if err != nil {
		return nil, fmt.Errorf("llc object: %w", err)
	}
	if f.Class != elf.ELFCLASS64 || f.Type != elf.ET_REL || f.Machine != machine {
		return nil, fmt.Errorf("llc object: %v %v %v, want a relocatable %v object", f.Class, f.Type, f.Machine, machine)
	}
	o := &llvmObject{byName: map[string]int{}}
	index := make([]int, len(f.Sections)) // ELF section index → o.sections, or -1
	for i, s := range f.Sections {
		index[i] = -1
		if s.Flags&elf.SHF_ALLOC == 0 || s.Size == 0 {
			continue
		}
		if s.Size >= llvmSectionSpan {
			return nil, fmt.Errorf("llc object: section %s of %d bytes", s.Name, s.Size)
		}
		sec := llvmSection{name: s.Name, addr: uint64(len(o.sections)+1) * llvmSectionSpan, size: s.Size,
			exec: s.Flags&elf.SHF_EXECINSTR != 0, write: s.Flags&elf.SHF_WRITE != 0}
		if s.Type != elf.SHT_NOBITS {
			if sec.data, err = s.Data(); err != nil {
				return nil, fmt.Errorf("llc object: section %s: %w", s.Name, err)
			}
		}
		index[i] = len(o.sections)
		o.sections = append(o.sections, sec)
	}
	symbols, err := f.Symbols()
	if err != nil {
		return nil, fmt.Errorf("llc object: %w", err)
	}
	// value is a symbol's address, or ok=false when it is undefined.
	value := func(s elf.Symbol) (uint64, int, bool) {
		switch {
		case s.Section == elf.SHN_ABS:
			return s.Value, -1, true
		case s.Section == elf.SHN_UNDEF || s.Section >= elf.SHN_LORESERVE || int(s.Section) >= len(index) || index[s.Section] < 0:
			return 0, -1, false
		}
		k := index[s.Section]
		return o.sections[k].addr + s.Value, k, true
	}
	for _, s := range symbols {
		addr, sec, ok := value(s)
		if !ok || sec < 0 || s.Name == "" {
			continue
		}
		typ := elf.ST_TYPE(s.Info)
		if typ != elf.STT_FUNC && typ != elf.STT_OBJECT && typ != elf.STT_NOTYPE {
			continue
		}
		if typ == elf.STT_NOTYPE && elf.ST_BIND(s.Info) == elf.STB_LOCAL && strings.HasPrefix(s.Name, "$") {
			// An AArch64 mapping symbol ($x: code follows, $d: data),
			// which names no function or object.
			continue
		}
		if _, dup := o.byName[s.Name]; dup {
			return nil, fmt.Errorf("llc object: symbol %s defined twice", s.Name)
		}
		o.byName[s.Name] = len(o.syms)
		o.syms = append(o.syms, llvmSym{name: s.Name, addr: addr, size: s.Size, sec: sec,
			fn: typ == elf.STT_FUNC, object: typ == elf.STT_OBJECT})
	}
	for _, s := range f.Sections {
		if s.Type != elf.SHT_RELA || int(s.Info) >= len(index) || index[s.Info] < 0 {
			if s.Type == elf.SHT_REL {
				return nil, fmt.Errorf("llc object: REL section %s", s.Name)
			}
			continue
		}
		target := &o.sections[index[s.Info]]
		rela, err := s.Data()
		if err != nil {
			return nil, fmt.Errorf("llc object: %s: %w", s.Name, err)
		}
		if len(rela)%24 != 0 {
			return nil, fmt.Errorf("llc object: %s is not a RELA table", s.Name)
		}
		type reloc struct {
			typ         uint32
			off, target uint64
		}
		var relocs []reloc
		for k := 0; k < len(rela); k += 24 {
			off := binary.LittleEndian.Uint64(rela[k:])
			info := binary.LittleEndian.Uint64(rela[k+8:])
			addend := int64(binary.LittleEndian.Uint64(rela[k+16:]))
			si := int(info >> 32)
			if si == 0 || si > len(symbols) {
				return nil, fmt.Errorf("llc object: %s: relocation against symbol %d", s.Name, si)
			}
			sv, _, ok := value(symbols[si-1])
			if !ok {
				return nil, fmt.Errorf("llc object: relocation against undefined symbol %s", symbols[si-1].Name)
			}
			relocs = append(relocs, reloc{typ: uint32(info), off: off, target: sv + uint64(addend)})
		}
		if machine == elf.EM_RISCV {
			// A %pcrel_lo relocation names its auipc, whose %pcrel_hi
			// relocation's target it completes: those go first.
			hi := map[uint64]uint64{}
			for _, r := range relocs {
				if elf.R_RISCV(r.typ) == elf.R_RISCV_PCREL_HI20 {
					hi[target.addr+r.off] = r.target
				}
			}
			for _, r := range relocs {
				if err := target.relocateRV(elf.R_RISCV(r.typ), r.off, r.target, hi); err != nil {
					return nil, err
				}
			}
			continue
		}
		for _, r := range relocs {
			if err := target.relocate(machine, r.typ, r.off, r.target); err != nil {
				return nil, err
			}
		}
	}
	return o, nil
}

// relocate applies one relocation of type typ at off: the target is S + A.
func (s *llvmSection) relocate(machine elf.Machine, typ uint32, off, target uint64) error {
	p := s.addr + off
	put32 := func(v int64) error {
		if off+4 > uint64(len(s.data)) || v != int64(int32(v)) {
			return fmt.Errorf("llc object: relocation at %s+%#x out of range", s.name, off)
		}
		binary.LittleEndian.PutUint32(s.data[off:], uint32(int32(v)))
		return nil
	}
	switch {
	case machine == elf.EM_X86_64 && (elf.R_X86_64(typ) == elf.R_X86_64_PC32 || elf.R_X86_64(typ) == elf.R_X86_64_PLT32):
		return put32(int64(target - p))
	case machine == elf.EM_X86_64 && elf.R_X86_64(typ) == elf.R_X86_64_64,
		machine == elf.EM_AARCH64 && elf.R_AARCH64(typ) == elf.R_AARCH64_ABS64:
		if off+8 > uint64(len(s.data)) {
			return fmt.Errorf("llc object: relocation at %s+%#x out of range", s.name, off)
		}
		binary.LittleEndian.PutUint64(s.data[off:], target)
		return nil
	case machine == elf.EM_AARCH64 && elf.R_AARCH64(typ) == elf.R_AARCH64_PREL32:
		return put32(int64(target - p))
	case machine == elf.EM_AARCH64:
		return s.relocateA64(elf.R_AARCH64(typ), off, p, target)
	}
	return fmt.Errorf("llc object: relocation type %d at %s+%#x", typ, s.name, off)
}

// relocateA64 applies an AArch64 instruction relocation (the ELF for
// the Arm 64-bit Architecture's): the instruction word at off, at
// address p, gets the field of S + A = target its type names.
func (s *llvmSection) relocateA64(typ elf.R_AARCH64, off, p, target uint64) error {
	if off+4 > uint64(len(s.data)) {
		return fmt.Errorf("llc object: relocation at %s+%#x out of range", s.name, off)
	}
	w := binary.LittleEndian.Uint32(s.data[off:])
	branch := func(bits uint, at uint) error {
		d := int64(target - p)
		if d&3 != 0 || d>>2 != d>>2<<(64-bits)>>(64-bits) {
			return fmt.Errorf("llc object: branch relocation at %s+%#x out of range", s.name, off)
		}
		fieldMask := uint32(1)<<bits - 1
		w = w&^(fieldMask<<at) | uint32(d>>2)&fieldMask<<at
		return nil
	}
	lo12 := func(shift uint) error {
		if target&(1<<shift-1) != 0 {
			return fmt.Errorf("llc object: misaligned :lo12: relocation at %s+%#x", s.name, off)
		}
		w = w&^(0xfff<<10) | uint32(target&0xfff>>shift)<<10
		return nil
	}
	var err error
	switch typ {
	case elf.R_AARCH64_CALL26, elf.R_AARCH64_JUMP26:
		err = branch(26, 0)
	case elf.R_AARCH64_CONDBR19:
		err = branch(19, 5)
	case elf.R_AARCH64_TSTBR14:
		err = branch(14, 5)
	case elf.R_AARCH64_ADR_PREL_PG_HI21, elf.R_AARCH64_ADR_PREL_PG_HI21_NC, elf.R_AARCH64_ADR_PREL_LO21:
		d := int64(target - p)
		if typ != elf.R_AARCH64_ADR_PREL_LO21 {
			d = int64(target&^0xfff-p&^0xfff) >> 12
		}
		if d != d<<43>>43 {
			return fmt.Errorf("llc object: adr relocation at %s+%#x out of range", s.name, off)
		}
		w = w&^(3<<29|0x7ffff<<5) | uint32(d&3)<<29 | uint32(d>>2&0x7ffff)<<5
	case elf.R_AARCH64_ADD_ABS_LO12_NC, elf.R_AARCH64_LDST8_ABS_LO12_NC:
		err = lo12(0)
	case elf.R_AARCH64_LDST16_ABS_LO12_NC:
		err = lo12(1)
	case elf.R_AARCH64_LDST32_ABS_LO12_NC:
		err = lo12(2)
	case elf.R_AARCH64_LDST64_ABS_LO12_NC:
		err = lo12(3)
	case elf.R_AARCH64_LDST128_ABS_LO12_NC:
		err = lo12(4)
	default:
		return fmt.Errorf("llc object: relocation type %v at %s+%#x", typ, s.name, off)
	}
	if err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(s.data[off:], w)
	return nil
}

// relocateRV applies a RISC-V relocation (the RISC-V ELF psABI's) of
// type typ at off, whose S + A is target: hi holds the targets of the
// section's %pcrel_hi relocations by the address of their auipc, which a
// %pcrel_lo relocation names as its target. Relaxation relocations are
// refused: a linker relaxing the code would rewrite what was validated.
func (s *llvmSection) relocateRV(typ elf.R_RISCV, off, target uint64, hi map[uint64]uint64) error {
	p := s.addr + off
	word := func(n uint64) (uint64, error) {
		if off+n > uint64(len(s.data)) {
			return 0, fmt.Errorf("llc object: relocation at %s+%#x out of range", s.name, off)
		}
		switch n {
		case 2:
			return uint64(binary.LittleEndian.Uint16(s.data[off:])), nil
		case 4:
			return uint64(binary.LittleEndian.Uint32(s.data[off:])), nil
		}
		return binary.LittleEndian.Uint64(s.data[off:]), nil
	}
	put := func(n, v uint64) {
		switch n {
		case 2:
			binary.LittleEndian.PutUint16(s.data[off:], uint16(v))
		case 4:
			binary.LittleEndian.PutUint32(s.data[off:], uint32(v))
		default:
			binary.LittleEndian.PutUint64(s.data[off:], v)
		}
	}
	// split is a PC-relative displacement d as auipc's upper 20 bits and
	// the sign-extended low 12 the instruction after adds.
	split := func(d int64) (uint32, uint32, error) {
		if d != int64(int32(d)) || d+0x800 != int64(int32(d+0x800)) {
			return 0, 0, fmt.Errorf("llc object: PC-relative relocation at %s+%#x out of range", s.name, off)
		}
		return uint32((d+0x800)>>12) & 0xfffff, uint32(d) & 0xfff, nil
	}
	insn := func(f func(w uint32) (uint32, error)) error {
		w, err := word(4)
		if err != nil {
			return err
		}
		nw, err := f(uint32(w))
		if err != nil {
			return err
		}
		put(4, uint64(nw))
		return nil
	}
	pcrel := func(bits uint) (int64, error) {
		d := int64(target - p)
		if d&1 != 0 || d != d<<(64-bits)>>(64-bits) {
			return 0, fmt.Errorf("llc object: branch relocation at %s+%#x out of range", s.name, off)
		}
		return d, nil
	}
	switch typ {
	case elf.R_RISCV_64:
		if _, err := word(8); err != nil {
			return err
		}
		put(8, target)
	case elf.R_RISCV_32_PCREL:
		d := int64(target - p)
		if _, err := word(4); err != nil || d != int64(int32(d)) {
			return fmt.Errorf("llc object: relocation at %s+%#x out of range", s.name, off)
		}
		put(4, uint64(d))
	case elf.R_RISCV_ADD32, elf.R_RISCV_SUB32, elf.R_RISCV_ADD64, elf.R_RISCV_SUB64:
		n := uint64(4)
		if typ == elf.R_RISCV_ADD64 || typ == elf.R_RISCV_SUB64 {
			n = 8
		}
		v, err := word(n)
		if err != nil {
			return err
		}
		if typ == elf.R_RISCV_ADD32 || typ == elf.R_RISCV_ADD64 {
			put(n, v+target)
		} else {
			put(n, v-target)
		}
	case elf.R_RISCV_PCREL_HI20:
		return insn(func(w uint32) (uint32, error) {
			h, _, err := split(int64(target - p))
			return w&0xfff | h<<12, err
		})
	case elf.R_RISCV_PCREL_LO12_I, elf.R_RISCV_PCREL_LO12_S:
		full, ok := hi[target]
		if !ok {
			return fmt.Errorf("llc object: %%pcrel_lo at %s+%#x names no %%pcrel_hi", s.name, off)
		}
		return insn(func(w uint32) (uint32, error) {
			_, lo, err := split(int64(full - target))
			if typ == elf.R_RISCV_PCREL_LO12_I {
				return w&0xfffff | lo<<20, err
			}
			return w&0x01fff07f | lo>>5<<25 | lo&31<<7, err
		})
	case elf.R_RISCV_CALL, elf.R_RISCV_CALL_PLT:
		// auipc, then jalr: the pair reaches target.
		h, lo, err := split(int64(target - p))
		if err != nil {
			return err
		}
		if err := insn(func(w uint32) (uint32, error) { return w&0xfff | h<<12, nil }); err != nil {
			return err
		}
		off += 4
		return insn(func(w uint32) (uint32, error) { return w&0xfffff | lo<<20, nil })
	case elf.R_RISCV_BRANCH:
		return insn(func(w uint32) (uint32, error) {
			d, err := pcrel(13)
			return riscvPatchBranchImm(w, d), err
		})
	case elf.R_RISCV_JAL:
		return insn(func(w uint32) (uint32, error) {
			d, err := pcrel(21)
			return riscvPatchJumpImm(w, d), err
		})
	case elf.R_RISCV_RVC_BRANCH, elf.R_RISCV_RVC_JUMP:
		h, err := word(2)
		if err != nil {
			return err
		}
		bits := uint(9)
		if typ == elf.R_RISCV_RVC_JUMP {
			bits = 12
		}
		d, err := pcrel(bits)
		if err != nil {
			return err
		}
		if typ == elf.R_RISCV_RVC_JUMP {
			put(2, h&^0x1ffc|rvcJumpField(uint64(d)))
		} else {
			put(2, h&^0x1c7c|rvcBranchField(uint64(d)))
		}
	default:
		return fmt.Errorf("llc object: relocation type %v at %s+%#x", typ, s.name, off)
	}
	return nil
}

// symbol returns the defined symbol name.
func (o *llvmObject) symbol(name string) (*llvmSym, bool) {
	i, ok := o.byName[name]
	if !ok {
		return nil, false
	}
	return &o.syms[i], true
}

// section returns the section holding address a.
func (o *llvmObject) section(a uint64) (*llvmSection, bool) {
	k := int(a/llvmSectionSpan) - 1
	if k < 0 || k >= len(o.sections) || a-o.sections[k].addr >= o.sections[k].size {
		return nil, false
	}
	return &o.sections[k], true
}

// object returns the smallest data symbol (STT_OBJECT) holding address
// a: llc may merge globals into one local object (RISC-V's
// .L_MergedGlobals) that also holds each of them.
func (o *llvmObject) object(a uint64) (*llvmSym, bool) {
	var best *llvmSym
	for i := range o.syms {
		s := &o.syms[i]
		if s.object && a >= s.addr && a < s.addr+s.size && (best == nil || s.size < best.size) {
			best = s
		}
	}
	return best, best != nil
}

// bytesAt is the n bytes at a, when a section holds them all.
func (o *llvmObject) bytesAt(a uint64, n int) ([]byte, bool) {
	s, ok := o.section(a)
	if !ok || s.data == nil || a-s.addr+uint64(n) > uint64(len(s.data)) {
		return nil, false
	}
	return s.data[a-s.addr : a-s.addr+uint64(n)], true
}

// code is the bytes of function symbol s.
func (o *llvmObject) code(s *llvmSym) ([]byte, error) {
	sec := &o.sections[s.sec]
	if !s.fn || !sec.exec || sec.data == nil || s.addr+s.size > sec.addr+uint64(len(sec.data)) {
		return nil, fmt.Errorf("%s is not a function of an executable section", s.name)
	}
	return sec.data[s.addr-sec.addr : s.addr-sec.addr+s.size], nil
}

// ValidateLLVMObject checks obj, llc's object of m's LLVM IR (symbols maps
// each function to its symbol, codegen.LLVMSymbols): the runtime
// instruction by instruction (llvm_runtime.go), the constants byte by
// byte, and every function by lifting its code and proving the lifted
// value graph equal to its MIR's. A function proved is recorded as
// machine-proved with the graph proof; one not proved as unverified with
// the reason. An error is an object that is not llc's of m.
func ValidateLLVMObject(m *Module, obj []byte, symbols map[string]string, rep *Report) error {
	record := func(fn *Function, after hash.Hash, g *vg.Graph, ra, rb int32, reason string) {
		v := PassValidation{Pass: stageEncode, Function: fn.Name, Before: fn.Hash(), After: after}
		if reason == "" {
			v.claim(relMachineValueGraph, machineGraphPayload(g, ra, rb))
			rep.MachineProved = append(rep.MachineProved, fn.Name)
		} else {
			v.Unverified = "llc code not proved equal to its MIR: " + reason
			rep.MachineDecoded = append(rep.MachineDecoded, MachineGap{Function: fn.Name, Reason: reason})
		}
		rep.Validation = append(rep.Validation, v)
	}
	machine, check, lift := elf.EM_X86_64, checkLLVMRuntimeX86, liftLLVMX86
	switch m.Target {
	case X86_64:
	case AArch64:
		machine, check, lift = elf.EM_AARCH64, checkLLVMRuntimeAArch64, liftLLVMAArch64
	case RISCV64:
		machine, check, lift = elf.EM_RISCV, checkLLVMRuntimeRISCV, liftLLVMRISCV
	default:
		return fmt.Errorf("llc object for %s: the LLVM path builds x86-64, AArch64 and RISC-V", m.Target)
	}
	o, err := loadLLVMObject(obj, machine)
	if err != nil {
		return err
	}
	if err := check(o, m, symbols); err != nil {
		return err
	}
	data, err := checkLLVMData(o, m)
	if err != nil {
		return err
	}
	names := map[uint64]string{} // function addresses → MIR names
	for i := range m.Functions {
		if s, ok := o.symbol(symbols[m.Functions[i].Name]); ok && s.fn {
			names[s.addr] = m.Functions[i].Name
		}
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		s, ok := o.symbol(symbols[fn.Name])
		if !ok {
			return fmt.Errorf("llc object: no code for %s (symbol %q)", fn.Name, symbols[fn.Name])
		}
		code, err := o.code(s)
		if err != nil {
			return fmt.Errorf("llc object: %w", err)
		}
		g := &vg.Graph{}
		ra, rb, err := proveLLVMFunction(g, o, m, fn, s, names, data, lift)
		reason := ""
		if err != nil {
			reason = err.Error()
		}
		record(fn, hash.Bytes(code), g, ra, rb, reason)
	}
	return nil
}

// llvmLifter lifts a function's llc code for one target.
type llvmLifter func(o *llvmObject, m *Module, fn *Function, s *llvmSym, names map[uint64]string, data *llvmData) (*Function, error)

// proveLLVMFunction lifts fn's llc code (symbol s) into g with lift and
// proves it equal to fn's MIR.
func proveLLVMFunction(g *vg.Graph, o *llvmObject, m *Module, fn *Function, s *llvmSym, names map[uint64]string, data *llvmData, lift llvmLifter) (ra, rb int32, err error) {
	ref, err := expandLLVMVectors(llvmStaticAddrs(llvmReference(fn, data, m.Target), data), m.VectorLanes(), m.Target)
	if err != nil {
		return 0, 0, err
	}
	tso := m.Target == X86_64
	if m.Target == AArch64 {
		ref = threadConstantExits(ref, true)
	}
	ra, ok := valueGraphLLVM(g, ref, tso)
	if !ok {
		return 0, 0, fmt.Errorf("MIR has no value graph (irreducible or over %d nodes)", vgBudget)
	}
	lifted, err := lift(o, m, fn, s, names, data)
	if err != nil {
		return 0, 0, fmt.Errorf("lift: %w", err)
	}
	lifted = mergeTails(lifted, func(v Value) bool { return v.Kind == VReg && v.ID >= llcTemp0 })
	if m.Target == AArch64 {
		lifted = threadConstantExits(lifted, false)
	}
	if rb, ok = valueGraphLLVM(g, llvmStaticAddrs(lifted, data), tso); !ok {
		return 0, 0, fmt.Errorf("lifted code has no value graph (irreducible or over %d nodes)", vgBudget)
	}
	if !vg.Prove(g, ra, rb, vgBudget) {
		return 0, 0, fmt.Errorf("value graphs of the lifted code and the MIR not proved equal")
	}
	return ra, rb, nil
}

// llvmData locates m's data in llc's object: the constants (hi.rodata)
// and the zero-initialized items (hi.bss), each with its items.
type llvmData struct {
	rodata, bss    *llvmSym
	consts, static []DataSym
	constBytes     []byte
	args, ptr, end *llvmSym
	// arena: the main thread's arena record of a module with threads,
	// whose arena words are at %fs:0 and %fs:8 (ptr and end are nil).
	arena *llvmSym
}

// checkLLVMData checks that the object's constants are m's, byte for
// byte, and its writable data large enough, and locates the runtime's
// words.
func checkLLVMData(o *llvmObject, m *Module) (*llvmData, error) {
	d := &llvmData{}
	d.constBytes, d.consts = m.Constants()
	size, static := m.StaticData()
	byOffset := func(x, y DataSym) int { return x.Offset - y.Offset }
	d.consts = slices.SortedStableFunc(slices.Values(d.consts), byOffset)
	d.static = slices.SortedStableFunc(slices.Values(static), byOffset)
	var ok bool
	if d.rodata, ok = o.symbol(llvmRodata); !ok {
		return nil, fmt.Errorf("llc object: no %s", llvmRodata)
	}
	want := d.constBytes
	if len(want) == 0 {
		want = []byte{0}
	}
	got, ok := o.bytesAt(d.rodata.addr, len(want))
	if !ok || d.rodata.size != uint64(len(want)) || !bytes.Equal(got, want) || o.sections[d.rodata.sec].write {
		return nil, fmt.Errorf("llc object: %s is not the module's constants", llvmRodata)
	}
	if size > 0 {
		if d.bss, ok = o.symbol(llvmBSS); !ok || d.bss.size != uint64(size) || !o.sections[d.bss.sec].write {
			return nil, fmt.Errorf("llc object: %s is not the module's %d bytes of data", llvmBSS, size)
		}
	}
	words := []struct {
		name string
		at   **llvmSym
		size uint64
	}{{llvmArgs, &d.args, 8}, {llvmArenaPtr, &d.ptr, 8}, {llvmArenaEnd, &d.end, 8}}
	if m.Threads() {
		// Each thread's arena pointer and end are at %fs:0 and %fs:8;
		// the main thread's record is hi.arena.
		words = []struct {
			name string
			at   **llvmSym
			size uint64
		}{{llvmArgs, &d.args, 8}, {llvmArena, &d.arena, 16}}
	}
	for _, w := range words {
		s, ok := o.symbol(w.name)
		if !ok || s.size != w.size || !o.sections[s.sec].write {
			return nil, fmt.Errorf("llc object: no %d-byte %s", w.size, w.name)
		}
		*w.at = s
	}
	return d, nil
}

// dataItem returns the data item of items (by offset) an address at byte
// off is reckoned from: the item holding it, else the nearest after it
// (a header word just before an item), else the last before it. Any is
// the address: OpDataAddr of the item plus the distance.
func dataItem(items []DataSym, off int) (DataSym, bool) {
	i := sort.Search(len(items), func(i int) bool { return items[i].Offset > off }) - 1
	switch {
	case i >= 0 && off < items[i].Offset+max(items[i].Size, 1):
		return items[i], true
	case i+1 < len(items):
		return items[i+1], true
	case i >= 0:
		return items[i], true
	}
	return DataSym{}, false
}

// constant is the n-byte little-endian constant at byte off of the
// module's constants.
func (d *llvmData) constant(off, n int) (uint64, bool) {
	if off < 0 || off+n > len(d.constBytes) {
		return 0, false
	}
	var v uint64
	for i := n - 1; i >= 0; i-- {
		v = v<<8 | uint64(d.constBytes[off+i])
	}
	return v, true
}

// llvmReference is fn as the LLVM path's value graph reads it: a system
// call has the operands it passes to the kernel (sysOperands); a load of
// a constant item at a constant index is the constant (the items are
// immutable, and llc folds such loads, as the lifter does), and the
// binary64 comparisons are over P = a ≤ b and Q = b ≤ a (fle), which
// hold together exactly when a = b, and both fail exactly when a and b
// are unordered: a = b is P ∧ Q, a < b is P ∧ ¬Q, a ≠ b (unordered or
// not) ¬(P ∧ Q). x86's ucomisd sets its flags from that order, and the
// lifter reads every condition after it over P and Q (llcX86.ucomi).
func llvmReference(fn *Function, d *llvmData, target Target) *Function {
	items := map[int]DataSym{}
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			if inst.Op != OpDataAddr || inst.Dst.Kind != VReg {
				continue
			}
			if i := slices.IndexFunc(d.consts, func(s DataSym) bool { return s.Name == inst.Target }); i >= 0 {
				items[inst.Dst.ID] = d.consts[i]
			}
		}
	}
	out := *fn
	out.Blocks = slices.Clone(fn.Blocks)
	next := maxVReg(fn) + 1
	vreg := func() Value {
		next++
		return regValue(next - 1)
	}
	for bi := range out.Blocks {
		blk := &out.Blocks[bi]
		var insts []Inst
		for _, inst := range blk.Insts {
			switch inst.Op {
			case OpLoad, OpLoadByte:
				if v, ok := llvmConstantLoad(&inst, items, d); ok {
					inst = Inst{Op: OpMov, Dst: inst.Dst, A: immediate(v)}
				}
			case OpSys:
				// Only the operands the kernel reads, as the lifter
				// recovers them from the argument registers.
				inst.Args, _ = kernelArgs(&inst, target)
			case OpFreeTop:
				// As the IR releases the array A (codegen.LLVM): the
				// arena pointer becomes its block, A − 8, when the array
				// ends at the arena pointer, and is kept otherwise.
				n, bytes, end, top, block := vreg(), vreg(), vreg(), vreg(), vreg()
				insts = append(insts,
					Inst{Op: OpLoad, Dst: n, A: inst.A, B: immediate(^uint64(0))},
					Inst{Op: OpShl, Dst: bytes, A: n, B: immediate(3)},
					Inst{Op: OpAdd, Dst: end, A: inst.A, B: bytes},
					Inst{Op: OpHeapMark, Dst: top},
					Inst{Op: OpSub, Dst: block, A: inst.A, B: immediate(8)})
				next := vreg()
				insts = append(insts, Inst{Op: OpSelect, Dst: next, Cmp: CondEq, A: end, B: top, C: block, D: top})
				inst = Inst{Op: OpHeapReset, A: next}
			case OpFEq, OpFNe, OpFLt:
				p, q := vreg(), vreg()
				insts = append(insts, Inst{Op: OpFLe, Dst: p, A: inst.A, B: inst.B}, Inst{Op: OpFLe, Dst: q, A: inst.B, B: inst.A})
				if inst.Op == OpFLt {
					nq := vreg()
					insts = append(insts, Inst{Op: OpXor, Dst: nq, A: q, B: immediate(1)})
					q = nq
				}
				if inst.Op != OpFNe {
					inst = Inst{Op: OpAnd, Dst: inst.Dst, A: p, B: q}
					break
				}
				eq := vreg()
				insts = append(insts, Inst{Op: OpAnd, Dst: eq, A: p, B: q})
				inst = Inst{Op: OpXor, Dst: inst.Dst, A: eq, B: immediate(1)}
			}
			insts = append(insts, inst)
		}
		blk.Insts = insts
	}
	return &out
}

// llvmConstantLoad is the constant a load of a constant item at a
// constant index reads.
func llvmConstantLoad(inst *Inst, items map[int]DataSym, d *llvmData) (uint64, bool) {
	if inst.A.Kind != VReg || inst.B.Kind != Immediate {
		return 0, false
	}
	item, ok := items[inst.A.ID]
	if !ok {
		return 0, false
	}
	off, n := int64(inst.B.Imm)*8, 8
	if inst.Op == OpLoadByte {
		off, n = int64(inst.B.Imm), 1
	}
	if off < math.MinInt32 || off > math.MaxInt32 {
		return 0, false
	}
	return d.constant(item.Offset+int(off), n)
}

// llvmStaticAddrs is fn with the address of each zero-initialized item
// written as hi.bss's address plus the item's offset: llc may address one
// item from a register holding another's (hi%digits as hi%stdout plus
// the distance between them), so the graphs compare offsets into one
// section, not symbols.
func llvmStaticAddrs(fn *Function, d *llvmData) *Function {
	out := *fn
	out.Blocks = slices.Clone(fn.Blocks)
	next := maxVReg(fn) + 1
	for bi := range out.Blocks {
		blk := &out.Blocks[bi]
		var insts []Inst
		for _, inst := range blk.Insts {
			if inst.Op == OpDataAddr {
				if i := slices.IndexFunc(d.static, func(s DataSym) bool { return s.Name == inst.Target }); i >= 0 {
					t := regValue(next)
					next++
					insts = append(insts, Inst{Op: OpDataAddr, Dst: t, Target: llvmBSS},
						Inst{Op: OpAdd, Dst: inst.Dst, A: t, B: immediate(uint64(d.static[i].Offset))})
					continue
				}
			}
			insts = append(insts, inst)
		}
		blk.Insts = insts
	}
	return &out
}

// valueGraphLLVM is valueGraph for the LLVM path's proofs, of the MIR
// (llvmReference) and of llc's lifted code alike: comparisons against
// constants are canonical (vgBuilder.llvm), and with tso (x86-64) an
// atomic get is a load, x86-64's seq_cst load being a plain mov
// (vgBuilder.tso); AArch64's is ldar, which an ordinary load is not.
func valueGraphLLVM(g *vg.Graph, fn *Function, tso bool) (int32, bool) {
	return buildValueGraph(g, tailCallsAsLoops(fn), nil, nil, nil, tso, true, nil)
}

// checkLLVMRuntimeX86 checks the object's runtime functions instruction
// by instruction against llvmRuntimeX86: each symbol's code decodes to
// exactly its listing, branches reaching its labels and calls and data
// references the symbols it names.
func checkLLVMRuntimeX86(o *llvmObject, m *Module, symbols map[string]string) error {
	for _, rt := range llvmRuntimeX86(m, symbols) {
		s, ok := o.symbol(rt.name)
		if !ok {
			return fmt.Errorf("llc object: no runtime function %s", rt.name)
		}
		code, err := o.code(s)
		if err != nil {
			return fmt.Errorf("llc object: %w", err)
		}
		var insts []x86asm.Inst
		var pcs []uint64
		for at := 0; at < len(code); {
			in, err := x86asm.Decode(code[at:], 64)
			if err != nil {
				return fmt.Errorf("llc object: %s+%#x: %w", rt.name, at, err)
			}
			insts = append(insts, in)
			pcs = append(pcs, s.addr+uint64(at))
			at += in.Len
		}
		if len(insts) != len(rt.lines) {
			return fmt.Errorf("llc object: runtime function %s has %d instructions, want %d", rt.name, len(insts), len(rt.lines))
		}
		labels := map[uint64]string{}
		for i, l := range rt.lines {
			if l.label != "" {
				labels[pcs[i]] = l.label
			}
		}
		for i, in := range insts {
			if got := llvmDecodedText(o, in, pcs[i], labels); got != rt.lines[i].want {
				return fmt.Errorf("llc object: %s instruction %d is %q, want %q", rt.name, i, got, rt.lines[i].want)
			}
		}
	}
	return nil
}

// llvmDecodedText renders a decoded instruction as rtLine.want lists it:
// GNU syntax, with symbols for RIP-relative operands, and branches and
// calls naming their target's label or symbol.
func llvmDecodedText(o *llvmObject, in x86asm.Inst, pc uint64, labels map[uint64]string) string {
	name := func(a uint64) string {
		if l, ok := labels[a]; ok {
			return l
		}
		for i := range o.syms {
			if o.syms[i].addr == a && (o.syms[i].fn || o.syms[i].object) {
				return o.syms[i].name
			}
		}
		return fmt.Sprintf("%#x", a)
	}
	if rel, ok := in.Args[0].(x86asm.Rel); ok {
		return strings.ToLower(in.Op.String()) + " " + name(pc+uint64(in.Len)+uint64(int64(rel)))
	}
	return x86asm.GNUSyntax(in, pc, func(a uint64) (string, uint64) {
		if s, ok := o.object(a); ok {
			return s.name, s.addr
		}
		return "", 0
	})
}

// checkLLVMRuntimeAArch64 checks the object's runtime functions
// instruction by instruction against llvmRuntimeAArch64: each symbol's
// code decodes to exactly its listing (llvmDecodedTextArm), branches
// reaching its labels and calls the symbols they name, and each data
// address the page and :lo12: offset of the symbol its line names.
func checkLLVMRuntimeAArch64(o *llvmObject, m *Module, symbols map[string]string) error {
	for _, rt := range llvmRuntimeAArch64(m, symbols) {
		s, ok := o.symbol(rt.name)
		if !ok {
			return fmt.Errorf("llc object: no runtime function %s", rt.name)
		}
		code, err := o.code(s)
		if err != nil {
			return fmt.Errorf("llc object: %w", err)
		}
		if len(code) != 4*len(rt.lines) {
			return fmt.Errorf("llc object: runtime function %s has %d bytes of code, want %d instructions", rt.name, len(code), len(rt.lines))
		}
		labels := map[uint64]string{}
		for i, l := range rt.lines {
			if l.label != "" {
				labels[s.addr+uint64(4*i)] = l.label
			}
		}
		for i, l := range rt.lines {
			in, err := arm64asm.Decode(code[4*i : 4*i+4])
			if err != nil {
				return fmt.Errorf("llc object: %s+%#x: %w", rt.name, 4*i, err)
			}
			want, err := llvmExpandWantArm(o, l.want)
			if err != nil {
				return err
			}
			if got := llvmDecodedTextArm(o, in, s.addr+uint64(4*i), labels); got != want {
				return fmt.Errorf("llc object: %s instruction %d is %q, want %q", rt.name, i, got, want)
			}
		}
	}
	return nil
}

// llvmDecodedTextArm renders a decoded AArch64 instruction as
// llvmRuntimeAArch64's wants list it: GNU syntax, with a branch's or
// call's target its label or symbol, and adrp's the page address.
func llvmDecodedTextArm(o *llvmObject, in arm64asm.Inst, pc uint64, labels map[uint64]string) string {
	text := arm64asm.GNUSyntax(in)
	for _, a := range in.Args {
		rel, ok := a.(arm64asm.PCRel)
		if !ok {
			continue
		}
		var target string
		if in.Op == arm64asm.ADRP {
			target = fmt.Sprintf("%#x", pc&^0xfff+uint64(rel))
		} else {
			t := pc + uint64(rel)
			target = fmt.Sprintf("%#x", t)
			if l, ok := labels[t]; ok {
				target = l
			} else {
				for i := range o.syms {
					if o.syms[i].addr == t && o.syms[i].fn {
						target = o.syms[i].name
						break
					}
				}
			}
		}
		return strings.Replace(text, rel.String(), target, 1)
	}
	return text
}

// llvmExpandWantArm resolves the data addresses a want names: {page:S}
// is symbol S's 4 KiB page, {lo12:S} its offset in the page (an add's
// immediate), {mem:S} that offset as a load's or store's operand.
func llvmExpandWantArm(o *llvmObject, want string) (string, error) {
	for {
		i := strings.Index(want, "{")
		if i < 0 {
			return want, nil
		}
		j := strings.Index(want[i:], "}")
		if j < 0 {
			return "", fmt.Errorf("llc object: runtime data address %q", want[i:])
		}
		kind, name, ok := strings.Cut(want[i+1:i+j], ":")
		s, found := o.symbol(name)
		if !ok || !found {
			return "", fmt.Errorf("llc object: runtime data address %q", want[i:])
		}
		var v string
		switch kind {
		case "page":
			v = fmt.Sprintf("%#x", s.addr&^0xfff)
		case "lo12":
			v = fmt.Sprintf("%#x", s.addr&0xfff)
		case "mem":
			if s.addr&0xfff != 0 {
				v = fmt.Sprintf(",#%d", s.addr&0xfff)
			}
		default:
			return "", fmt.Errorf("llc object: runtime data address %q", want[i:])
		}
		want = want[:i] + v + want[i+j+1:]
	}
}
