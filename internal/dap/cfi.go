package dap

import (
	"debug/elf"
	"errors"
	"fmt"
	"sort"
)

// cie is a Common Information Entry of .eh_frame.
type cie struct {
	codeAlign uint64
	dataAlign int64
	ra        uint64
	enc       byte // FDE pointer encoding (augmentation R)
	init      []byte
}

// fde is a Frame Description Entry: the call frame instructions of the
// code in [lo, hi).
type fde struct {
	lo, hi uint64
	cie    *cie
	instr  []byte
}

// Pointer encodings (DW_EH_PE_*).
const (
	peAbsptr  = 0x00
	peUleb128 = 0x01
	peUdata2  = 0x02
	peUdata4  = 0x03
	peUdata8  = 0x04
	peSleb128 = 0x09
	peSdata2  = 0x0a
	peSdata4  = 0x0b
	peSdata8  = 0x0c
	pePcrel   = 0x10
	peOmit    = 0xff
)

// parseEhFrame decodes .eh_frame loaded at addr.
func parseEhFrame(data []byte, addr uint64) ([]fde, error) {
	cies := map[int]*cie{}
	var out []fde
	b := &buf{data: data}
	for b.off < len(data) {
		start := b.off
		length := uint64(b.u32())
		if b.err != nil {
			return nil, fmt.Errorf(".eh_frame: %w", b.err)
		}
		if length == 0 {
			break // terminator
		}
		if length == 0xffffffff {
			return nil, errors.New(".eh_frame: 64-bit entries are not supported")
		}
		end := b.off + int(length)
		if end > len(data) {
			return nil, fmt.Errorf(".eh_frame: entry at %#x overruns the section", start)
		}
		idAt := b.off
		id := b.u32()
		if id == 0 {
			c, err := parseCIE(&buf{data: data[:end], off: b.off}, addr)
			if err != nil {
				return nil, fmt.Errorf(".eh_frame: CIE at %#x: %w", start, err)
			}
			cies[start] = c
		} else {
			c, ok := cies[idAt-int(id)]
			if !ok {
				return nil, fmt.Errorf(".eh_frame: FDE at %#x names no CIE", start)
			}
			fb := &buf{data: data[:end], off: b.off}
			lo := readEncoded(fb, c.enc, addr)
			size := readEncoded(fb, c.enc&0x0f, addr)
			if c.enc != peOmit {
				// Augmentation data of an FDE ("z" CIEs only, which are the
				// only ones with an R encoding here).
				fb.bytes(int(fb.uleb()))
			}
			if fb.err != nil {
				return nil, fmt.Errorf(".eh_frame: FDE at %#x: %w", start, fb.err)
			}
			out = append(out, fde{lo: lo, hi: lo + size, cie: c, instr: data[fb.off:end]})
		}
		b.off = end
	}
	sort.Slice(out, func(i, j int) bool { return out[i].lo < out[j].lo })
	return out, nil
}

func parseCIE(b *buf, addr uint64) (*cie, error) {
	version := b.u8()
	aug := b.cstring()
	c := &cie{enc: peOmit}
	c.codeAlign = b.uleb()
	c.dataAlign = b.sleb()
	if version == 1 {
		c.ra = uint64(b.u8())
	} else {
		c.ra = b.uleb()
	}
	if len(aug) > 0 {
		if aug[0] != 'z' {
			return nil, fmt.Errorf("augmentation %q", aug)
		}
		n := int(b.uleb())
		augEnd := b.off + n
		for _, a := range aug[1:] {
			switch a {
			case 'R':
				c.enc = b.u8()
			case 'P':
				readEncoded(b, b.u8(), addr)
			case 'L':
				b.u8()
			case 'S':
			default:
				return nil, fmt.Errorf("augmentation %q", aug)
			}
		}
		if b.err == nil && b.off > augEnd {
			return nil, errors.New("augmentation data overruns its length")
		}
		b.off = augEnd
	}
	if c.enc == peOmit {
		c.enc = peAbsptr
	}
	if b.err != nil {
		return nil, b.err
	}
	c.init = b.data[b.off:]
	return c, nil
}

// readEncoded reads a pointer in encoding enc from section data loaded at
// addr.
func readEncoded(b *buf, enc byte, addr uint64) uint64 {
	pos := addr + uint64(b.off)
	var v uint64
	switch enc & 0x0f {
	case peAbsptr, peUdata8, peSdata8:
		v = b.u64()
	case peUleb128:
		v = b.uleb()
	case peUdata2:
		v = uint64(b.u16())
	case peSdata2:
		v = uint64(int64(int16(b.u16())))
	case peUdata4:
		v = uint64(b.u32())
	case peSdata4:
		v = uint64(int64(int32(b.u32())))
	case peSleb128:
		v = uint64(b.sleb())
	default:
		b.err = fmt.Errorf("pointer encoding %#x", enc)
		return 0
	}
	switch enc & 0x70 {
	case 0:
	case pePcrel:
		v += pos
	default:
		b.err = fmt.Errorf("pointer encoding %#x", enc)
	}
	return v
}

// Register rules of a frame.
const (
	ruleUnspecified = iota
	ruleUndefined
	ruleSame
	ruleOffset    // saved at CFA + off
	ruleValOffset // the value is CFA + off
	ruleRegister  // in register reg
)

type rule struct {
	kind int
	off  int64
	reg  uint64
}

// frameRules are the CFA and register rules at one address.
type frameRules struct {
	cfaReg uint64
	cfaOff int64
	regs   map[uint64]rule
	ra     uint64
}

func (fr frameRules) clone() frameRules {
	out := fr
	out.regs = make(map[uint64]rule, len(fr.regs))
	for k, v := range fr.regs {
		out.regs[k] = v
	}
	return out
}

// fdeAt is the FDE covering addr.
func (p *program) fdeAt(addr uint64) *fde {
	i := sort.Search(len(p.fdes), func(i int) bool { return p.fdes[i].lo > addr }) - 1
	if i < 0 || addr >= p.fdes[i].hi {
		return nil
	}
	return &p.fdes[i]
}

// rulesAt runs the call frame instructions up to addr.
func (p *program) rulesAt(addr uint64) (frameRules, error) {
	f := p.fdeAt(addr)
	if f == nil {
		return frameRules{}, fmt.Errorf("no call frame information for %#x", addr)
	}
	fr := frameRules{regs: map[uint64]rule{}, ra: f.cie.ra}
	if _, err := execCFI(f.cie, f.cie.init, &fr, nil, f.lo, ^uint64(0)); err != nil {
		return frameRules{}, err
	}
	initial := fr.clone()
	if _, err := execCFI(f.cie, f.instr, &fr, &initial, f.lo, addr); err != nil {
		return frameRules{}, err
	}
	return fr, nil
}

// execCFI runs call frame instructions from location loc until the
// location passes target.
func execCFI(c *cie, instr []byte, fr *frameRules, initial *frameRules, loc, target uint64) (uint64, error) {
	b := &buf{data: instr}
	var stack []frameRules
	restore := func(reg uint64) {
		if initial == nil {
			delete(fr.regs, reg)
			return
		}
		if r, ok := initial.regs[reg]; ok {
			fr.regs[reg] = r
		} else {
			delete(fr.regs, reg)
		}
	}
	advance := func(delta uint64) bool {
		loc += delta * c.codeAlign
		return loc > target
	}
	for b.off < len(instr) && b.err == nil {
		op := b.u8()
		switch op & 0xc0 {
		case 0x40:
			if advance(uint64(op & 0x3f)) {
				return loc, nil
			}
			continue
		case 0x80:
			fr.regs[uint64(op&0x3f)] = rule{kind: ruleOffset, off: int64(b.uleb()) * c.dataAlign}
			continue
		case 0xc0:
			restore(uint64(op & 0x3f))
			continue
		}
		switch op {
		case 0x00: // nop
		case 0x01: // set_loc
			newLoc := readEncoded(b, c.enc, 0)
			if newLoc > target {
				return newLoc, nil
			}
			loc = newLoc
		case 0x02:
			if advance(uint64(b.u8())) {
				return loc, nil
			}
		case 0x03:
			if advance(uint64(b.u16())) {
				return loc, nil
			}
		case 0x04:
			if advance(uint64(b.u32())) {
				return loc, nil
			}
		case 0x05: // offset_extended
			reg := b.uleb()
			fr.regs[reg] = rule{kind: ruleOffset, off: int64(b.uleb()) * c.dataAlign}
		case 0x06: // restore_extended
			restore(b.uleb())
		case 0x07: // undefined
			fr.regs[b.uleb()] = rule{kind: ruleUndefined}
		case 0x08: // same_value
			fr.regs[b.uleb()] = rule{kind: ruleSame}
		case 0x09: // register
			reg := b.uleb()
			fr.regs[reg] = rule{kind: ruleRegister, reg: b.uleb()}
		case 0x0a: // remember_state
			stack = append(stack, fr.clone())
		case 0x0b: // restore_state
			if len(stack) == 0 {
				return loc, errors.New("call frame information restores an unremembered state")
			}
			*fr = stack[len(stack)-1]
			stack = stack[:len(stack)-1]
		case 0x0c: // def_cfa
			fr.cfaReg = b.uleb()
			fr.cfaOff = int64(b.uleb())
		case 0x0d: // def_cfa_register
			fr.cfaReg = b.uleb()
		case 0x0e: // def_cfa_offset
			fr.cfaOff = int64(b.uleb())
		case 0x11: // offset_extended_sf
			reg := b.uleb()
			fr.regs[reg] = rule{kind: ruleOffset, off: b.sleb() * c.dataAlign}
		case 0x12: // def_cfa_sf
			fr.cfaReg = b.uleb()
			fr.cfaOff = b.sleb() * c.dataAlign
		case 0x13: // def_cfa_offset_sf
			fr.cfaOff = b.sleb() * c.dataAlign
		case 0x14: // val_offset
			reg := b.uleb()
			fr.regs[reg] = rule{kind: ruleValOffset, off: int64(b.uleb()) * c.dataAlign}
		case 0x15: // val_offset_sf
			reg := b.uleb()
			fr.regs[reg] = rule{kind: ruleValOffset, off: b.sleb() * c.dataAlign}
		case 0x2e: // GNU_args_size
			b.uleb()
		case 0x2f: // GNU_negative_offset_extended
			reg := b.uleb()
			fr.regs[reg] = rule{kind: ruleOffset, off: -int64(b.uleb()) * c.dataAlign}
		default:
			return loc, fmt.Errorf("unsupported call frame instruction %#x", op)
		}
	}
	return loc, b.err
}

// abi is what the unwinder and the location evaluator know of a
// machine's DWARF register numbering: the stack pointer's column, the
// column a regSet keeps the pc in, the registers a callee preserves
// (their values in a caller's frame are recovered by the callee frames'
// rules, while every other register is unknown there), and the columns
// of the vector registers.
type abi struct {
	sp, pc      uint64
	calleeSaved []uint64
	vectorLo    uint64
	vectorHi    uint64
}

var (
	// x86-64: rsp is 7, the return address column 16 holds rip; rbx,
	// rbp and r12–r15 are preserved; xmm0–xmm15 are 17–32.
	x86ABI = &abi{sp: 7, pc: 16, calleeSaved: []uint64{3, 6, 12, 13, 14, 15}, vectorLo: 17, vectorHi: 32}
	// AArch64: x0–x30 are 0–30 and sp 31; the pc has no column, so a
	// regSet keeps it in 32; x19–x29 are preserved (x29 the frame
	// pointer; the link register x30 is the return address column);
	// v0–v31 are 64–95.
	arm64ABI = &abi{sp: 31, pc: 32, calleeSaved: []uint64{19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29}, vectorLo: 64, vectorHi: 95}
)

// abiOf is the register numbering of the machine m, nil for a machine
// hidap does not debug natively.
func abiOf(m elf.Machine) *abi {
	switch m {
	case elf.EM_X86_64:
		return x86ABI
	case elf.EM_AARCH64:
		return arm64ABI
	}
	return nil
}

// regSet holds the general register columns of a frame (and the pc, in
// its abi's pc column), which of them are known, and where each known
// one is kept: in the thread's register (slotLive), saved in the stack
// slot at that address by a callee, or nowhere a write could reach
// (slotNone).
type regSet struct {
	v     [33]uint64
	slot  [33]uint64
	known uint64
}

const (
	slotLive = 0
	slotNone = ^uint64(0)
)

// set records the value of the live register col.
func (r *regSet) set(col uint64, v uint64) { r.setAt(col, v, slotLive) }

func (r *regSet) setAt(col uint64, v, slot uint64) {
	r.v[col] = v
	r.slot[col] = slot
	r.known |= 1 << col
}

func (r *regSet) get(col uint64) (uint64, bool) {
	if col >= uint64(len(r.v)) || r.known&(1<<col) == 0 {
		return 0, false
	}
	return r.v[col], true
}

// frame is one activation found by unwinding.
type frame struct {
	pc    uint64 // runtime address
	cfa   uint64
	regs  regSet
	fn    *function
	depth int
}

// lookupPC is the link-time address that identifies the frame's code: a
// caller frame's pc is a return address, which may already be the next
// line or function, so its call instruction is looked up instead.
func (f *frame) lookupPC(bias uint64) uint64 {
	if f.depth > 0 {
		return f.pc - bias - 1
	}
	return f.pc - bias
}

// rulesPC is the link-time address whose call frame rules give the
// frame's CFA and saved registers: those in force where it resumes. A
// caller frame resumes at its return address, where the rules already
// account for the stack words a callee-pops callee freed on return (the
// caller re-reserves them next); its call instruction's rules would place
// the CFA too high by them. A return address past the end of the call's
// FDE (a call that never returns, last in its function) has no rules of
// its own: the call's apply.
func (p *program) rulesPC(f *frame, bias uint64) uint64 {
	at := f.lookupPC(bias)
	if f.depth > 0 && p.fdeAt(at) != nil && p.fdeAt(at+1) == p.fdeAt(at) {
		return at + 1
	}
	return at
}

const maxFrames = 4096

// unwind walks the stack from the registers of a stopped thread, using
// .eh_frame; read reads a word of the stopped program's memory.
func (p *program) unwind(top regSet, bias uint64, read func(uint64) (uint64, error)) ([]frame, error) {
	a := p.abi
	if a == nil {
		return nil, fmt.Errorf("no unwinder for %v code", p.machine)
	}
	var out []frame
	regs := top
	for depth := range maxFrames {
		pc, _ := regs.get(a.pc)
		f := frame{pc: pc, regs: regs, depth: depth}
		addr := f.lookupPC(bias)
		f.fn = p.funcAt(addr)
		fr, err := p.rulesAt(p.rulesPC(&f, bias))
		if err != nil {
			if depth == 0 {
				return []frame{f}, nil
			}
			return out, nil
		}
		base, ok := regs.get(fr.cfaReg)
		if !ok {
			return append(out, f), nil
		}
		f.cfa = uint64(int64(base) + fr.cfaOff)
		if depth > 0 && f.cfa <= out[len(out)-1].cfa {
			return out, nil // no progress: stop rather than loop
		}
		out = append(out, f)
		// The return address: saved by the frame, or (a leaf that keeps
		// it in a link register) in the register the rules name.
		var retAddr uint64
		switch ra := fr.regs[fr.ra]; {
		case ra.kind == ruleOffset:
			v, err := read(uint64(int64(f.cfa) + ra.off))
			if err != nil {
				return out, nil
			}
			retAddr = v
		case ra.kind == ruleRegister:
			retAddr, _ = regs.get(ra.reg)
		case fr.ra != a.pc && (ra.kind == ruleUnspecified || ra.kind == ruleSame):
			retAddr, _ = regs.get(fr.ra)
		}
		if retAddr == 0 {
			return out, nil // the outermost frame
		}
		var caller regSet
		for _, col := range a.calleeSaved {
			r := fr.regs[col]
			switch r.kind {
			case ruleUnspecified, ruleSame:
				if v, ok := regs.get(col); ok {
					caller.setAt(col, v, regs.slot[col])
				}
			case ruleOffset:
				at := uint64(int64(f.cfa) + r.off)
				if v, err := read(at); err == nil {
					caller.setAt(col, v, at)
				}
			case ruleValOffset:
				caller.setAt(col, uint64(int64(f.cfa)+r.off), slotNone)
			case ruleRegister:
				if v, ok := regs.get(r.reg); ok {
					caller.setAt(col, v, slotNone)
				}
			}
		}
		caller.setAt(a.sp, f.cfa, slotNone)
		caller.setAt(a.pc, retAddr, slotNone)
		regs = caller
	}
	return out, nil
}

// errUnavailable is a value the frame's registers cannot recover.
var errUnavailable = errors.New("unavailable")

// errOptimizedOut is a variable with no location at the frame's code.
var errOptimizedOut = errors.New("optimized out")

// machineState reads a stopped program for the location evaluator.
type machineState struct {
	abi   *abi
	frame *frame
	bias  uint64
	read  func(uint64) (uint64, error)
	// vector reads the low 64 bits of vector register n of the innermost
	// frame.
	vector func(n int) (uint64, error)
	fb     []byte
}

// paramPlace is where a parameter is in frame f.
func (p *program) paramPlace(prm *param, m machineState) (place, error) {
	pc := m.frame.lookupPC(m.bias)
	for _, l := range prm.locs {
		if pc >= l.lo && pc < l.hi {
			return locate(l.expr, m)
		}
	}
	return place{}, errOptimizedOut
}

// paramValue is the value of a parameter in frame f.
func (p *program) paramValue(prm *param, m machineState) (uint64, error) {
	pl, err := p.paramPlace(prm, m)
	if err != nil {
		return 0, err
	}
	return m.load(pl)
}

type placeKind uint8

const (
	inRegister placeKind = iota // a general register of the frame
	inVector                    // a vector register of the innermost frame
	inMemory                    // the word at addr
	computed                    // a value with no storage
)

// place is where a DWARF location description puts a value: DWARF
// register reg (a vector register for inVector), the word at addr, or the
// computed value.
type place struct {
	kind  placeKind
	reg   uint64
	addr  uint64
	value uint64
}

func registerPlace(col uint64, m machineState) (place, error) {
	if col >= m.abi.vectorLo && col <= m.abi.vectorHi {
		if m.frame.depth > 0 || m.vector == nil {
			return place{}, errUnavailable
		}
		return place{kind: inVector, reg: col}, nil
	}
	if _, ok := m.frame.regs.get(col); !ok {
		return place{}, errUnavailable
	}
	return place{kind: inRegister, reg: col}, nil
}

// load reads the value at p.
func (m machineState) load(p place) (uint64, error) {
	switch p.kind {
	case inRegister:
		v, _ := m.frame.regs.get(p.reg)
		return v, nil
	case inVector:
		return m.vector(int(p.reg - m.abi.vectorLo))
	case inMemory:
		return m.read(p.addr)
	}
	return p.value, nil
}

// locate evaluates a DWARF location description to the place it names.
func locate(expr []byte, m machineState) (place, error) {
	b := &buf{data: expr}
	var stack []uint64
	pop := func() (uint64, error) {
		if len(stack) == 0 {
			return 0, errors.New("location expression underflows its stack")
		}
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		return v, nil
	}
	reg := func(col uint64) (uint64, error) {
		if col >= m.abi.vectorLo && col <= m.abi.vectorHi {
			if m.frame.depth > 0 || m.vector == nil {
				return 0, errUnavailable
			}
			return m.vector(int(col - m.abi.vectorLo))
		}
		v, ok := m.frame.regs.get(col)
		if !ok {
			return 0, errUnavailable
		}
		return v, nil
	}
	isValue := false
	for b.off < len(expr) {
		op := b.u8()
		switch {
		case op >= 0x50 && op <= 0x6f: // reg0..reg31: the value is the register
			if b.off != len(expr) {
				return place{}, errors.New("register location with pieces")
			}
			return registerPlace(uint64(op-0x50), m)
		case op == 0x90: // regx
			col := b.uleb()
			if b.off != len(expr) {
				return place{}, errors.New("register location with pieces")
			}
			return registerPlace(col, m)
		case op >= 0x70 && op <= 0x8f: // breg0..breg31
			off := b.sleb()
			v, err := reg(uint64(op - 0x70))
			if err != nil {
				return place{}, err
			}
			stack = append(stack, uint64(int64(v)+off))
		case op == 0x92: // bregx
			col := b.uleb()
			off := b.sleb()
			v, err := reg(col)
			if err != nil {
				return place{}, err
			}
			stack = append(stack, uint64(int64(v)+off))
		case op == 0x91: // fbreg
			off := b.sleb()
			if len(m.fb) == 0 {
				return place{}, errors.New("DW_OP_fbreg without a frame base")
			}
			base, err := evalAddress(m.fb, m)
			if err != nil {
				return place{}, err
			}
			stack = append(stack, uint64(int64(base)+off))
		case op == 0x9c: // call_frame_cfa
			if m.frame.cfa == 0 {
				return place{}, errUnavailable
			}
			stack = append(stack, m.frame.cfa)
		case op == 0x03: // addr
			stack = append(stack, b.u64()+m.bias)
		case op >= 0x30 && op <= 0x4f: // lit0..lit31
			stack = append(stack, uint64(op-0x30))
		case op == 0x08:
			stack = append(stack, uint64(b.u8()))
		case op == 0x09:
			stack = append(stack, uint64(int64(int8(b.u8()))))
		case op == 0x0a:
			stack = append(stack, uint64(b.u16()))
		case op == 0x0b:
			stack = append(stack, uint64(int64(int16(b.u16()))))
		case op == 0x0c:
			stack = append(stack, uint64(b.u32()))
		case op == 0x0d:
			stack = append(stack, uint64(int64(int32(b.u32()))))
		case op == 0x0e, op == 0x0f:
			stack = append(stack, b.u64())
		case op == 0x10:
			stack = append(stack, b.uleb())
		case op == 0x11:
			stack = append(stack, uint64(b.sleb()))
		case op == 0x23: // plus_uconst
			v, err := pop()
			if err != nil {
				return place{}, err
			}
			stack = append(stack, v+b.uleb())
		case op == 0x22: // plus
			x, err := pop()
			if err != nil {
				return place{}, err
			}
			y, err := pop()
			if err != nil {
				return place{}, err
			}
			stack = append(stack, x+y)
		case op == 0x1c: // minus
			x, err := pop()
			if err != nil {
				return place{}, err
			}
			y, err := pop()
			if err != nil {
				return place{}, err
			}
			stack = append(stack, y-x)
		case op == 0x06: // deref
			a, err := pop()
			if err != nil {
				return place{}, err
			}
			v, err := m.read(a)
			if err != nil {
				return place{}, err
			}
			stack = append(stack, v)
		case op == 0x9f: // stack_value
			isValue = true
			if b.off != len(expr) {
				return place{}, errors.New("DW_OP_stack_value with pieces")
			}
		default:
			return place{}, fmt.Errorf("unsupported location operation %#x", op)
		}
		if b.err != nil {
			return place{}, b.err
		}
	}
	v, err := pop()
	switch {
	case err != nil:
		return place{}, err
	case isValue:
		return place{kind: computed, value: v}, nil
	}
	return place{kind: inMemory, addr: v}, nil
}

// evalAddress evaluates a DWARF expression that computes an address (a
// frame base).
func evalAddress(expr []byte, m machineState) (uint64, error) {
	if len(expr) == 1 && expr[0] == 0x9c {
		if m.frame.cfa == 0 {
			return 0, errUnavailable
		}
		return m.frame.cfa, nil
	}
	if len(expr) == 1 && expr[0] >= 0x50 && expr[0] <= 0x6f {
		v, ok := m.frame.regs.get(uint64(expr[0] - 0x50))
		if !ok {
			return 0, errUnavailable
		}
		return v, nil
	}
	return 0, fmt.Errorf("unsupported frame base expression % x", expr)
}
