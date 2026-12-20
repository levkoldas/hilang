package verify

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"strings"

	"golang.org/x/arch/x86/x86asm"
)

const (
	x86PageShift = 12
	x86PageSize  = 1 << x86PageShift
	x86PageMask  = x86PageSize - 1

	x86FlagCF = 1 << 0
	x86FlagPF = 1 << 2
	x86FlagZF = 1 << 6
	x86FlagSF = 1 << 7
	x86FlagIF = 1 << 9
	x86FlagDF = 1 << 10
	x86FlagOF = 1 << 11

	// X86FreestandingBase is the default link base of x86_64-unknown-none-elf images.
	X86FreestandingBase = uint64(0x100000)

	// X86MMIOUARTBase is where the machine maps a 16550-style UART's
	// eight byte registers into the physical address space: transmit
	// holding at +0 (a byte written goes to the console, Stdout), line
	// status at +5 (transmitter always empty: 0x60); every other
	// register reads 0 and ignores writes.
	X86MMIOUARTBase = uint64(0x10000000)
	x86MMIOUARTSize = 8

	x86MaxSteps = 50_000_000
)

// X86Machine is a pure-Go 64-bit x86-64 freestanding machine emulator with
// hardware device models for:
//   - 16550 COM1 UART (I/O ports 0x3f8 THR, 0x3fd LSR)
//   - a memory-mapped 16550-style UART at X86MMIOUARTBase, every access
//     to which MMIO records
//   - QEMU isa-debug-exit (I/O port 0xf4)
//   - 64-bit IDT (LIDT), interrupt enable flag (STI/CLI), and hardware
//     interrupt injection / IRETQ return.
type X86Machine struct {
	Regs   [16]uint64    // RAX..R15 in Intel register encoding order
	XMM    [16][2]uint64 // XMM0..XMM15 (lo, hi 64-bit lanes)
	RIP    uint64
	RFLAGS uint64
	CS     uint16

	IDTRBase  uint64
	IDTRLimit uint16
	IDTLoaded bool

	pages map[uint64][]byte

	Stdout   bytes.Buffer
	MMIO     []MMIOAccess // the device accesses in program order
	Halted   bool
	ExitCode int
	Signal   string
	Steps    int
}

// NewX86Machine creates an initialized 64-bit x86-64 machine ready to load an
// ELF executable, raw binary, or Intel HEX firmware image.
func NewX86Machine() *X86Machine {
	return &X86Machine{
		CS:     0x08,
		RFLAGS: 0x2, // reserved bit 1 always set
		pages:  make(map[uint64][]byte),
	}
}

// MMIOAccess is one access to a memory-mapped device register: its
// address, width in bytes, the value read or written, and the direction.
type MMIOAccess struct {
	Addr  uint64
	Width int
	Value uint64
	Write bool
}

// mmioUART reports whether the size bytes at addr touch the memory-mapped
// UART, and whether they lie inside its registers: an access straddling
// its range is a bus error (busError).
func (m *X86Machine) mmioUART(addr uint64, size int) (dev, inside bool) {
	end := addr + uint64(size)
	if end <= X86MMIOUARTBase || addr >= X86MMIOUARTBase+x86MMIOUARTSize {
		return false, false
	}
	return true, addr >= X86MMIOUARTBase && end <= X86MMIOUARTBase+x86MMIOUARTSize
}

// busError halts the machine as the bus faulting an access does: SIGBUS,
// status 128 + 7.
func (m *X86Machine) busError() {
	m.Halted, m.ExitCode, m.Signal = true, 135, "SIGBUS"
}

func (m *X86Machine) page(addr uint64) []byte {
	key := addr >> x86PageShift
	p, ok := m.pages[key]
	if !ok {
		p = make([]byte, x86PageSize)
		m.pages[key] = p
	}
	return p
}

func (m *X86Machine) readBytes(addr uint64, dst []byte) {
	for len(dst) > 0 {
		p := m.page(addr)
		off := int(addr & x86PageMask)
		n := copy(dst, p[off:])
		dst = dst[n:]
		addr += uint64(n)
	}
}

func (m *X86Machine) writeBytes(addr uint64, src []byte) {
	for len(src) > 0 {
		p := m.page(addr)
		off := int(addr & x86PageMask)
		n := copy(p[off:], src)
		src = src[n:]
		addr += uint64(n)
	}
}

func (m *X86Machine) readUint(addr uint64, size int) uint64 {
	if dev, inside := m.mmioUART(addr, size); dev {
		if !inside {
			m.busError()
			return 0
		}
		var v uint64
		if addr == X86MMIOUARTBase+5 {
			v = 0x60 // line status: transmit holding and shift registers empty
		}
		m.MMIO = append(m.MMIO, MMIOAccess{Addr: addr, Width: size, Value: v})
		return v
	}
	var buf [8]byte
	m.readBytes(addr, buf[:size])
	switch size {
	case 1:
		return uint64(buf[0])
	case 2:
		return uint64(binary.LittleEndian.Uint16(buf[:2]))
	case 4:
		return uint64(binary.LittleEndian.Uint32(buf[:4]))
	default:
		return binary.LittleEndian.Uint64(buf[:8])
	}
}

func (m *X86Machine) writeUint(addr uint64, size int, val uint64) {
	if dev, inside := m.mmioUART(addr, size); dev {
		if !inside {
			m.busError()
			return
		}
		val = maskSize(val, size)
		m.MMIO = append(m.MMIO, MMIOAccess{Addr: addr, Width: size, Value: val, Write: true})
		if addr == X86MMIOUARTBase {
			m.Stdout.WriteByte(byte(val))
		}
		return
	}
	var buf [8]byte
	switch size {
	case 1:
		buf[0] = byte(val)
	case 2:
		binary.LittleEndian.PutUint16(buf[:2], uint16(val))
	case 4:
		binary.LittleEndian.PutUint32(buf[:4], uint32(val))
	default:
		binary.LittleEndian.PutUint64(buf[:8], val)
	}
	m.writeBytes(addr, buf[:size])
}

func (m *X86Machine) readXMM(addr uint64) [2]uint64 {
	var buf [16]byte
	m.readBytes(addr, buf[:])
	return [2]uint64{binary.LittleEndian.Uint64(buf[0:8]), binary.LittleEndian.Uint64(buf[8:16])}
}

func (m *X86Machine) writeXMM(addr uint64, v [2]uint64) {
	var buf [16]byte
	binary.LittleEndian.PutUint64(buf[0:8], v[0])
	binary.LittleEndian.PutUint64(buf[8:16], v[1])
	m.writeBytes(addr, buf[:])
}

func (m *X86Machine) push64(v uint64) {
	m.Regs[4] -= 8 // RSP
	m.writeUint(m.Regs[4], 8, v)
}

func (m *X86Machine) pop64() uint64 {
	v := m.readUint(m.Regs[4], 8)
	m.Regs[4] += 8
	return v
}

// LoadELF loads all PT_LOAD segments of an x86-64 freestanding ELF image and
// sets RIP to its entry point.
func (m *X86Machine) LoadELF(elfBytes []byte) error {
	f, err := elf.NewFile(bytes.NewReader(elfBytes))
	if err != nil {
		return fmt.Errorf("x86emu elf: %w", err)
	}
	if f.Machine != elf.EM_X86_64 {
		return fmt.Errorf("x86emu elf: machine %s is not EM_X86_64", f.Machine)
	}
	loaded := 0
	for _, p := range f.Progs {
		if p.Type != elf.PT_LOAD {
			continue
		}
		if p.Filesz > 0 {
			if p.Off+p.Filesz > uint64(len(elfBytes)) {
				return errors.New("x86emu elf: PT_LOAD overruns file")
			}
			m.writeBytes(p.Vaddr, elfBytes[p.Off:p.Off+p.Filesz])
		}
		// Pages beyond Filesz up to Memsz are zero-initialized on demand.
		loaded++
	}
	if loaded == 0 {
		return errors.New("x86emu elf: no PT_LOAD segments")
	}
	m.RIP = f.Entry
	return nil
}

// LoadRawImage loads a flat firmware binary (--image=bin) at loadAddr and
// starts execution at loadAddr.
func (m *X86Machine) LoadRawImage(bin []byte, loadAddr uint64) error {
	if len(bin) == 0 {
		return errors.New("x86emu: empty raw image")
	}
	m.writeBytes(loadAddr, bin)
	m.RIP = loadAddr
	return nil
}

// LoadIntelHex parses an Intel HEX image (--image=hex) into memory and sets
// RIP to its start linear address (or the lowest loaded address if no type-05
// record is present).
func (m *X86Machine) LoadIntelHex(data []byte) error {
	var upper uint64
	var entry uint64
	hasEntry := false
	minAddr := ^uint64(0)
	eof := false
	for lineNo, rawLine := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		if line[0] != ':' {
			return fmt.Errorf("x86emu ihex line %d: missing ':'", lineNo+1)
		}
		rec, err := hex.DecodeString(line[1:])
		if err != nil || len(rec) < 5 {
			return fmt.Errorf("x86emu ihex line %d: malformed hex", lineNo+1)
		}
		var sum byte
		for _, b := range rec {
			sum += b
		}
		if sum != 0 {
			return fmt.Errorf("x86emu ihex line %d: checksum mismatch", lineNo+1)
		}
		count := int(rec[0])
		if len(rec) != count+5 {
			return fmt.Errorf("x86emu ihex line %d: byte count mismatch", lineNo+1)
		}
		addr := uint64(binary.BigEndian.Uint16(rec[1:3]))
		rectype := rec[3]
		payload := rec[4 : 4+count]
		switch rectype {
		case 0x00:
			full := upper + addr
			m.writeBytes(full, payload)
			if full < minAddr {
				minAddr = full
			}
		case 0x01:
			eof = true
		case 0x02:
			if count != 2 {
				return fmt.Errorf("x86emu ihex line %d: bad extended segment", lineNo+1)
			}
			upper = uint64(binary.BigEndian.Uint16(payload)) << 4
		case 0x04:
			if count != 2 {
				return fmt.Errorf("x86emu ihex line %d: bad extended linear address", lineNo+1)
			}
			upper = uint64(binary.BigEndian.Uint16(payload)) << 16
		case 0x05:
			if count != 4 {
				return fmt.Errorf("x86emu ihex line %d: bad start linear address", lineNo+1)
			}
			entry = uint64(binary.BigEndian.Uint32(payload))
			hasEntry = true
		}
	}
	if !eof {
		return errors.New("x86emu ihex: missing EOF record")
	}
	if hasEntry {
		m.RIP = entry
	} else if minAddr != ^uint64(0) {
		m.RIP = minAddr
	} else {
		return errors.New("x86emu ihex: no data records")
	}
	return nil
}

// IDTGateAddress decodes the 64-bit handler target address from IDT gate vector.
func (m *X86Machine) IDTGateAddress(vector uint8) (uint64, error) {
	if !m.IDTLoaded {
		return 0, errors.New("x86emu: IDT not loaded")
	}
	off := uint64(vector) * 16
	if off+15 > uint64(m.IDTRLimit) {
		return 0, fmt.Errorf("x86emu: vector %d exceeds IDT limit %d", vector, m.IDTRLimit)
	}
	var gate [16]byte
	m.readBytes(m.IDTRBase+off, gate[:])
	if gate[5]&0x80 == 0 {
		return 0, fmt.Errorf("x86emu: IDT gate %d not present", vector)
	}
	lo := uint64(binary.LittleEndian.Uint16(gate[0:2]))
	mid := uint64(binary.LittleEndian.Uint16(gate[6:8]))
	hi := uint64(binary.LittleEndian.Uint32(gate[8:12]))
	return lo | (mid << 16) | (hi << 32), nil
}

// InjectInterrupt delivers hardware interrupt or exception vector through the
// loaded 64-bit IDT, pushing the x86-64 interrupt frame (SS, RSP, RFLAGS, CS,
// RIP, plus optional error code) and jumping to the gate handler.
func (m *X86Machine) InjectInterrupt(vector uint8, hasErrCode bool, errCode uint64) error {
	target, err := m.IDTGateAddress(vector)
	if err != nil {
		return err
	}
	oldRSP := m.Regs[4]
	// Align interrupt stack to 16 bytes per Intel SDM Vol. 3 §6.14.2.
	m.Regs[4] &= ^uint64(0xf)
	m.push64(0) // SS
	m.push64(oldRSP)
	m.push64(m.RFLAGS)
	m.push64(uint64(m.CS))
	m.push64(m.RIP)
	if hasErrCode {
		m.push64(errCode)
	}
	m.RFLAGS &^= x86FlagIF // interrupt gate clears IF
	m.RIP = target
	return nil
}

// Run executes instructions until hi_halt (out 0xf4), HLT, trap, or step limit.
func (m *X86Machine) Run(maxSteps int) error {
	if maxSteps <= 0 {
		maxSteps = x86MaxSteps
	}
	for !m.Halted && m.Steps < maxSteps {
		if err := m.Step(); err != nil {
			return err
		}
	}
	if !m.Halted {
		return fmt.Errorf("x86emu: exceeded %d step limit at RIP=%#x", maxSteps, m.RIP)
	}
	return nil
}

// RunUntil executes until stop(m) returns true, the machine halts, or maxSteps elapses.
func (m *X86Machine) RunUntil(maxSteps int, stop func(*X86Machine) bool) error {
	if maxSteps <= 0 {
		maxSteps = x86MaxSteps
	}
	for !m.Halted && m.Steps < maxSteps {
		if stop != nil && stop(m) {
			return nil
		}
		if err := m.Step(); err != nil {
			return err
		}
	}
	return nil
}

// Step decodes and executes a single x86-64 instruction at RIP.
func (m *X86Machine) Step() error {
	var fetch [15]byte
	m.readBytes(m.RIP, fetch[:])
	m.Steps++

	// Handle instructions x86asm v0.28.0 does not decode: endbr64 & VEX BMI1/BMI2.
	if fetch[0] == 0xf3 && fetch[1] == 0x0f && fetch[2] == 0x1e && fetch[3] == 0xfa {
		m.RIP += 4
		return nil
	}
	if op, dst, rm, vvvv, ok := emuDecodeBMI(fetch[:]); ok {
		m.RIP += 5
		switch op {
		case "andn":
			v := ^m.Regs[vvvv] & m.Regs[rm]
			m.Regs[dst] = v
			m.setFlagsLogic(v, 8)
		case "shlx":
			m.Regs[dst] = m.Regs[rm] << (m.Regs[vvvv] & 63)
		case "sarx":
			m.Regs[dst] = uint64(int64(m.Regs[rm]) >> (m.Regs[vvvv] & 63))
		case "shrx":
			m.Regs[dst] = m.Regs[rm] >> (m.Regs[vvvv] & 63)
		}
		return nil
	}

	inst, err := x86asm.Decode(fetch[:], 64)
	if err != nil {
		return fmt.Errorf("x86emu decode at %#x (%x): %w", m.RIP, fetch[:8], err)
	}
	nextRIP := m.RIP + uint64(inst.Len)
	m.RIP = nextRIP

	// Handle REP prefix on string instructions (REP STOSB / REP MOVSB).
	hasRep := false
	for _, p := range inst.Prefix {
		if p == x86asm.PrefixREP {
			hasRep = true
		}
	}

	switch inst.Op {
	case x86asm.NOP:
		return nil
	case x86asm.CLD:
		m.RFLAGS &^= x86FlagDF
	case x86asm.STD:
		m.RFLAGS |= x86FlagDF
	case x86asm.CLI:
		m.RFLAGS &^= x86FlagIF
	case x86asm.STI:
		m.RFLAGS |= x86FlagIF
	case x86asm.MFENCE, x86asm.LFENCE, x86asm.SFENCE, x86asm.PAUSE:
		return nil
	case x86asm.HLT:
		m.Halted = true
	case x86asm.UD2:
		m.Halted = true
		m.ExitCode = 132
		m.Signal = "SIGILL"
	case x86asm.LIDT:
		addr, err := m.effAddr(inst.Args[0].(x86asm.Mem))
		if err != nil {
			return err
		}
		m.IDTRLimit = uint16(m.readUint(addr, 2))
		m.IDTRBase = m.readUint(addr+2, 8)
		m.IDTLoaded = true
	case x86asm.STOSB:
		m.execStosb(hasRep)
	case x86asm.MOVSB:
		m.execMovsb(hasRep)
	case x86asm.IN:
		port := uint16(m.readArg(inst.Args[1], inst.MemBytes))
		val := m.portIn(port)
		m.writeArg(inst.Args[0], val, inst.MemBytes)
	case x86asm.OUT:
		port := uint16(m.readArg(inst.Args[0], inst.MemBytes))
		val := m.readArg(inst.Args[1], inst.MemBytes)
		m.portOut(port, val)
	case x86asm.MOV:
		sz := m.opSize(inst)
		val := m.readArg(inst.Args[1], sz)
		m.writeArg(inst.Args[0], val, sz)
	case x86asm.MOVZX:
		srcSz := m.argSize(inst.Args[1], inst.MemBytes)
		dstSz := m.argSize(inst.Args[0], inst.MemBytes)
		val := m.readArg(inst.Args[1], srcSz)
		m.writeArg(inst.Args[0], val, dstSz)
	case x86asm.MOVSX, x86asm.MOVSXD:
		srcSz := m.argSize(inst.Args[1], inst.MemBytes)
		dstSz := m.argSize(inst.Args[0], inst.MemBytes)
		val := signExtend(m.readArg(inst.Args[1], srcSz), srcSz)
		m.writeArg(inst.Args[0], val, dstSz)
	case x86asm.LEA:
		addr, err := m.effAddr(inst.Args[1].(x86asm.Mem))
		if err != nil {
			return err
		}
		m.writeArg(inst.Args[0], addr, m.argSize(inst.Args[0], 8))
	case x86asm.XCHG:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArg(inst.Args[1], sz)
		m.writeArg(inst.Args[0], b, sz)
		m.writeArg(inst.Args[1], a, sz)
	case x86asm.PUSH:
		val := m.readArg(inst.Args[0], 8)
		m.push64(val)
	case x86asm.POP:
		val := m.pop64()
		m.writeArg(inst.Args[0], val, 8)
	case x86asm.CALL:
		target, err := m.branchTarget(inst.Args[0])
		if err != nil {
			return err
		}
		m.push64(m.RIP)
		m.RIP = target
	case x86asm.RET:
		m.RIP = m.pop64()
	case x86asm.IRETQ, x86asm.IRET, x86asm.IRETD:
		rip := m.pop64()
		cs := m.pop64()
		rflags := m.pop64()
		rsp := m.pop64()
		_ = m.pop64() // SS
		m.RIP = rip
		m.CS = uint16(cs)
		m.RFLAGS = rflags | 0x2
		m.Regs[4] = rsp
	case x86asm.JMP:
		target, err := m.branchTarget(inst.Args[0])
		if err != nil {
			return err
		}
		m.RIP = target
	case x86asm.JA, x86asm.JAE, x86asm.JB, x86asm.JBE, x86asm.JE, x86asm.JG, x86asm.JGE, x86asm.JL, x86asm.JLE, x86asm.JNE, x86asm.JNO, x86asm.JNP, x86asm.JNS, x86asm.JO, x86asm.JP, x86asm.JS:
		if m.cond(inst.Op) {
			target, err := m.branchTarget(inst.Args[0])
			if err != nil {
				return err
			}
			m.RIP = target
		}
	case x86asm.CMOVA, x86asm.CMOVAE, x86asm.CMOVB, x86asm.CMOVBE, x86asm.CMOVE, x86asm.CMOVG, x86asm.CMOVGE, x86asm.CMOVL, x86asm.CMOVLE, x86asm.CMOVNE, x86asm.CMOVNO, x86asm.CMOVNP, x86asm.CMOVNS, x86asm.CMOVO, x86asm.CMOVP, x86asm.CMOVS:
		sz := m.opSize(inst)
		val := m.readArg(inst.Args[1], sz)
		if m.cond(inst.Op) {
			m.writeArg(inst.Args[0], val, sz)
		} else if sz == 4 {
			// On x86-64, 32-bit CMOV still zeroes the upper 32 bits even when false.
			if r, ok := inst.Args[0].(x86asm.Reg); ok {
				if idx, rsz, _, ok := gprInfo(r); ok && rsz == 4 {
					m.Regs[idx] = uint64(uint32(m.Regs[idx]))
				}
			}
		}
	case x86asm.SETA, x86asm.SETAE, x86asm.SETB, x86asm.SETBE, x86asm.SETE, x86asm.SETG, x86asm.SETGE, x86asm.SETL, x86asm.SETLE, x86asm.SETNE, x86asm.SETNO, x86asm.SETNP, x86asm.SETNS, x86asm.SETO, x86asm.SETP, x86asm.SETS:
		var v uint64
		if m.cond(inst.Op) {
			v = 1
		}
		m.writeArg(inst.Args[0], v, 1)
	case x86asm.ADD:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		res := m.addWithFlags(a, b, 0, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.ADC:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		var c uint64
		if m.RFLAGS&x86FlagCF != 0 {
			c = 1
		}
		res := m.addWithFlags(a, b, c, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.SUB:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		res := m.subWithFlags(a, b, 0, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.SBB:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		var c uint64
		if m.RFLAGS&x86FlagCF != 0 {
			c = 1
		}
		res := m.subWithFlags(a, b, c, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.CMP:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		m.subWithFlags(a, b, 0, sz)
	case x86asm.INC:
		sz := m.opSize(inst)
		cf := m.RFLAGS & x86FlagCF
		a := m.readArg(inst.Args[0], sz)
		res := m.addWithFlags(a, 1, 0, sz)
		m.RFLAGS = (m.RFLAGS &^ x86FlagCF) | cf
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.DEC:
		sz := m.opSize(inst)
		cf := m.RFLAGS & x86FlagCF
		a := m.readArg(inst.Args[0], sz)
		res := m.subWithFlags(a, 1, 0, sz)
		m.RFLAGS = (m.RFLAGS &^ x86FlagCF) | cf
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.NEG:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		res := m.subWithFlags(0, a, 0, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.NOT:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		m.writeArg(inst.Args[0], ^a, sz)
	case x86asm.AND:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		res := a & b
		m.setFlagsLogic(res, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.OR:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		res := a | b
		m.setFlagsLogic(res, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.XOR:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		res := a ^ b
		m.setFlagsLogic(res, sz)
		m.writeArg(inst.Args[0], res, sz)
	case x86asm.TEST:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArgSignExtImm(inst.Args[1], sz)
		m.setFlagsLogic(a&b, sz)
	case x86asm.SHL, x86asm.SHR, x86asm.SAR, x86asm.ROL, x86asm.ROR:
		m.execShift(inst)
	case x86asm.IMUL:
		m.execIMul(inst)
	case x86asm.MUL:
		m.execMul(inst)
	case x86asm.IDIV:
		if err := m.execIDiv(inst); err != nil {
			return err
		}
	case x86asm.DIV:
		if err := m.execDiv(inst); err != nil {
			return err
		}
	case x86asm.CQO:
		if int64(m.Regs[0]) < 0 {
			m.Regs[2] = ^uint64(0)
		} else {
			m.Regs[2] = 0
		}
	case x86asm.CDQ:
		if int32(m.Regs[0]) < 0 {
			m.Regs[2] = 0xffffffff
		} else {
			m.Regs[2] = 0
		}
	case x86asm.CDQE:
		m.Regs[0] = uint64(int64(int32(m.Regs[0])))
	case x86asm.POPCNT:
		sz := m.opSize(inst)
		v := maskSize(m.readArg(inst.Args[1], sz), sz)
		cnt := uint64(bits.OnesCount64(v))
		m.writeArg(inst.Args[0], cnt, sz)
		m.RFLAGS &^= x86FlagCF | x86FlagOF | x86FlagSF | x86FlagPF | x86FlagZF
		if v == 0 {
			m.RFLAGS |= x86FlagZF
		}
	case x86asm.TZCNT, x86asm.BSF:
		sz := m.opSize(inst)
		v := maskSize(m.readArg(inst.Args[1], sz), sz)
		if v == 0 {
			m.RFLAGS |= x86FlagZF
			if inst.Op == x86asm.TZCNT {
				m.RFLAGS |= x86FlagCF
				m.writeArg(inst.Args[0], uint64(sz*8), sz)
			}
		} else {
			m.RFLAGS &^= x86FlagZF | x86FlagCF
			m.writeArg(inst.Args[0], uint64(bits.TrailingZeros64(v)), sz)
		}
	case x86asm.LZCNT:
		sz := m.opSize(inst)
		v := maskSize(m.readArg(inst.Args[1], sz), sz)
		if v == 0 {
			m.RFLAGS |= x86FlagCF
			m.RFLAGS &^= x86FlagZF
			m.writeArg(inst.Args[0], uint64(sz*8), sz)
		} else {
			cnt := uint64(bits.LeadingZeros64(v) - (64 - sz*8))
			m.RFLAGS &^= x86FlagCF | x86FlagZF
			if cnt == 0 {
				m.RFLAGS |= x86FlagZF
			}
			m.writeArg(inst.Args[0], cnt, sz)
		}
	case x86asm.BSR:
		sz := m.opSize(inst)
		v := maskSize(m.readArg(inst.Args[1], sz), sz)
		if v == 0 {
			m.RFLAGS |= x86FlagZF
		} else {
			m.RFLAGS &^= x86FlagZF
			m.writeArg(inst.Args[0], uint64(63-bits.LeadingZeros64(v)), sz)
		}
	case x86asm.XADD:
		sz := m.opSize(inst)
		a := m.readArg(inst.Args[0], sz)
		b := m.readArg(inst.Args[1], sz)
		res := m.addWithFlags(a, b, 0, sz)
		m.writeArg(inst.Args[0], res, sz)
		m.writeArg(inst.Args[1], a, sz)
	case x86asm.CMPXCHG:
		sz := m.opSize(inst)
		dst := m.readArg(inst.Args[0], sz)
		src := m.readArg(inst.Args[1], sz)
		acc := maskSize(m.Regs[0], sz)
		m.subWithFlags(acc, dst, 0, sz)
		if acc == dst {
			m.writeArg(inst.Args[0], src, sz)
		} else {
			m.writeGPR(0, sz, false, dst)
		}
	case x86asm.MOVUPS, x86asm.MOVAPS, x86asm.MOVAPD, x86asm.MOVDQA, x86asm.MOVDQU:
		v, err := m.readXMMArg(inst.Args[1])
		if err != nil {
			return err
		}
		if err := m.writeXMMArg(inst.Args[0], v); err != nil {
			return err
		}
	case x86asm.MOVQ, x86asm.MOVSD:
		if err := m.execMovQSD(inst); err != nil {
			return err
		}
	case x86asm.ADDSD, x86asm.SUBSD, x86asm.MULSD, x86asm.DIVSD, x86asm.SQRTSD, x86asm.MINSD, x86asm.MAXSD:
		if err := m.execFloatBin(inst); err != nil {
			return err
		}
	case x86asm.CMPSD_XMM:
		dst, ok := xmmIndex(inst.Args[0])
		if !ok {
			return fmt.Errorf("x86emu: CMPSD_XMM bad dst %v", inst.Args[0])
		}
		rhs, err := m.readXMMArg64(inst.Args[1])
		if err != nil {
			return err
		}
		a := math.Float64frombits(m.XMM[dst][0])
		b := math.Float64frombits(rhs)
		pred := uint8(inst.Args[2].(x86asm.Imm)) & 7
		unord := math.IsNaN(a) || math.IsNaN(b)
		var res bool
		switch pred {
		case 0: // EQ
			res = !unord && a == b
		case 1: // LT
			res = !unord && a < b
		case 2: // LE
			res = !unord && a <= b
		case 3: // UNORD
			res = unord
		case 4: // NEQ
			res = unord || a != b
		case 5: // NLT
			res = unord || !(a < b)
		case 6: // NLE
			res = unord || !(a <= b)
		case 7: // ORD
			res = !unord
		}
		if res {
			m.XMM[dst][0] = ^uint64(0)
		} else {
			m.XMM[dst][0] = 0
		}
	case x86asm.UCOMISD, x86asm.COMISD:
		if err := m.execUcomisd(inst); err != nil {
			return err
		}
	case x86asm.XORPD, x86asm.PXOR, x86asm.ANDPD, x86asm.PAND, x86asm.ORPD, x86asm.POR, x86asm.PADDQ, x86asm.PSUBQ,
		x86asm.PCMPEQD, x86asm.PUNPCKLQDQ, x86asm.PMULUDQ:
		if err := m.execXMMVecOp(inst); err != nil {
			return err
		}
	case x86asm.PSLLQ, x86asm.PSRLQ:
		dst, ok := xmmIndex(inst.Args[0])
		if !ok {
			return fmt.Errorf("x86emu: %s bad dst %v", inst.Op, inst.Args[0])
		}
		var cnt uint64
		if imm, ok := inst.Args[1].(x86asm.Imm); ok {
			cnt = uint64(uint8(imm))
		} else {
			v, err := m.readXMMArg64(inst.Args[1])
			if err != nil {
				return err
			}
			cnt = v
		}
		if cnt >= 64 {
			m.XMM[dst] = [2]uint64{0, 0}
		} else if inst.Op == x86asm.PSLLQ {
			m.XMM[dst][0] <<= cnt
			m.XMM[dst][1] <<= cnt
		} else {
			m.XMM[dst][0] >>= cnt
			m.XMM[dst][1] >>= cnt
		}
	case x86asm.PSHUFD:
		dst, ok := xmmIndex(inst.Args[0])
		if !ok {
			return fmt.Errorf("x86emu: PSHUFD bad dst %v", inst.Args[0])
		}
		src, err := m.readXMMArg(inst.Args[1])
		if err != nil {
			return err
		}
		imm := uint8(inst.Args[2].(x86asm.Imm))
		dwords := [4]uint32{
			uint32(src[0]), uint32(src[0] >> 32),
			uint32(src[1]), uint32(src[1] >> 32),
		}
		var out [4]uint32
		for i := range 4 {
			out[i] = dwords[(imm>>(2*i))&3]
		}
		m.XMM[dst] = [2]uint64{
			uint64(out[0]) | (uint64(out[1]) << 32),
			uint64(out[2]) | (uint64(out[3]) << 32),
		}
	case x86asm.CVTSI2SD:
		dst, ok := xmmIndex(inst.Args[0])
		if !ok {
			return fmt.Errorf("x86emu: CVTSI2SD bad dst %v", inst.Args[0])
		}
		srcSz := m.argSize(inst.Args[1], 8)
		iv := int64(signExtend(m.readArg(inst.Args[1], srcSz), srcSz))
		m.XMM[dst][0] = math.Float64bits(float64(iv))
	case x86asm.CVTTSD2SI:
		src, err := m.readXMMArg64(inst.Args[1])
		if err != nil {
			return err
		}
		f := math.Float64frombits(src)
		dstSz := m.argSize(inst.Args[0], 8)
		var iv uint64
		if math.IsNaN(f) || f >= float64(1<<63) || f < -float64(1<<63) {
			iv = 1 << 63 // x86 indefinite integer value
		} else {
			iv = uint64(int64(f))
		}
		m.writeArg(inst.Args[0], iv, dstSz)
	case x86asm.ROUNDSD:
		dst, ok := xmmIndex(inst.Args[0])
		if !ok {
			return fmt.Errorf("x86emu: ROUNDSD bad dst %v", inst.Args[0])
		}
		src, err := m.readXMMArg64(inst.Args[1])
		if err != nil {
			return err
		}
		imm := uint8(inst.Args[2].(x86asm.Imm))
		f := math.Float64frombits(src)
		switch imm & 3 {
		case 0:
			f = math.RoundToEven(f)
		case 1:
			f = math.Floor(f)
		case 2:
			f = math.Ceil(f)
		case 3:
			f = math.Trunc(f)
		}
		m.XMM[dst][0] = math.Float64bits(f)
	default:
		return fmt.Errorf("x86emu: unsupported instruction at %#x: %s", nextRIP-uint64(inst.Len), inst.String())
	}
	return nil
}

func emuDecodeBMI(b []byte) (op string, dst, rm, vvvv int, ok bool) {
	if len(b) < 5 || b[0] != 0xc4 || b[1]&0x1f != 2 || b[2]&0x84 != 0x80 || b[4]>>6 != 3 {
		return "", 0, 0, 0, false
	}
	pp := b[2] & 3
	switch {
	case b[3] == 0xf2 && pp == 0:
		op = "andn"
	case b[3] == 0xf7 && pp == 1:
		op = "shlx"
	case b[3] == 0xf7 && pp == 2:
		op = "sarx"
	case b[3] == 0xf7 && pp == 3:
		op = "shrx"
	default:
		return "", 0, 0, 0, false
	}
	dst = int(^b[1]>>7&1)<<3 | int(b[4]>>3&7)
	rm = int(^b[1]>>5&1)<<3 | int(b[4]&7)
	vvvv = int(^b[2] >> 3 & 15)
	return op, dst, rm, vvvv, true
}

func (m *X86Machine) portIn(port uint16) uint64 {
	switch port {
	case 0x3fd: // COM1 16550 Line Status Register: TX holding & shift empty
		return 0x60
	default:
		return 0
	}
}

func (m *X86Machine) portOut(port uint16, val uint64) {
	switch port {
	case 0x3f8: // COM1 16550 Transmit Holding Register
		m.Stdout.WriteByte(byte(val))
	case 0xf4: // QEMU isa-debug-exit
		m.ExitCode = int(val & 0xff)
		m.Halted = true
	}
}

func (m *X86Machine) execStosb(rep bool) {
	step := uint64(1)
	if m.RFLAGS&x86FlagDF != 0 {
		step = ^uint64(0)
	}
	al := byte(m.Regs[0])
	if !rep {
		m.writeUint(m.Regs[7], 1, uint64(al))
		m.Regs[7] += step
		return
	}
	count := m.Regs[1]
	if count == 0 {
		return
	}
	// Fast path for zero-filling .bss forward.
	if step == 1 && al == 0 {
		addr := m.Regs[7]
		rem := count
		for rem > 0 {
			key := addr >> x86PageShift
			off := addr & x86PageMask
			chunk := uint64(x86PageSize) - off
			if chunk > rem {
				chunk = rem
			}
			if p, ok := m.pages[key]; ok {
				clear(p[off : off+chunk])
			}
			addr += chunk
			rem -= chunk
		}
		m.Regs[7] += count
		m.Regs[1] = 0
		return
	}
	for count > 0 {
		m.writeUint(m.Regs[7], 1, uint64(al))
		m.Regs[7] += step
		count--
	}
	m.Regs[1] = 0
}

func (m *X86Machine) execMovsb(rep bool) {
	step := uint64(1)
	if m.RFLAGS&x86FlagDF != 0 {
		step = ^uint64(0)
	}
	if !rep {
		b := m.readUint(m.Regs[6], 1)
		m.writeUint(m.Regs[7], 1, b)
		m.Regs[6] += step
		m.Regs[7] += step
		return
	}
	for m.Regs[1] > 0 {
		b := m.readUint(m.Regs[6], 1)
		m.writeUint(m.Regs[7], 1, b)
		m.Regs[6] += step
		m.Regs[7] += step
		m.Regs[1]--
	}
}

func (m *X86Machine) effAddr(mem x86asm.Mem) (uint64, error) {
	var addr uint64
	if mem.Base != 0 {
		if mem.Base == x86asm.RIP {
			addr += m.RIP
		} else {
			idx, sz, _, ok := gprInfo(mem.Base)
			if !ok {
				return 0, fmt.Errorf("x86emu: unsupported base reg %v", mem.Base)
			}
			addr += maskSize(m.Regs[idx], sz)
		}
	}
	if mem.Index != 0 {
		idx, sz, _, ok := gprInfo(mem.Index)
		if !ok {
			return 0, fmt.Errorf("x86emu: unsupported index reg %v", mem.Index)
		}
		scale := uint64(mem.Scale)
		if scale == 0 {
			scale = 1
		}
		addr += maskSize(m.Regs[idx], sz) * scale
	}
	addr += uint64(mem.Disp)
	return addr, nil
}

func (m *X86Machine) branchTarget(arg x86asm.Arg) (uint64, error) {
	switch a := arg.(type) {
	case x86asm.Rel:
		return uint64(int64(m.RIP) + int64(a)), nil
	case x86asm.Reg:
		return m.readArg(a, 8), nil
	case x86asm.Mem:
		addr, err := m.effAddr(a)
		if err != nil {
			return 0, err
		}
		return m.readUint(addr, 8), nil
	default:
		return 0, fmt.Errorf("x86emu: unsupported branch target %T (%v)", arg, arg)
	}
}

func (m *X86Machine) opSize(inst x86asm.Inst) int {
	for _, a := range inst.Args {
		if a == nil {
			continue
		}
		if r, ok := a.(x86asm.Reg); ok {
			if _, sz, _, ok := gprInfo(r); ok {
				return sz
			}
			if r == x86asm.CS || r == x86asm.DS || r == x86asm.ES || r == x86asm.SS || r == x86asm.FS || r == x86asm.GS {
				return 2
			}
		}
	}
	if inst.MemBytes > 0 {
		return inst.MemBytes
	}
	if inst.DataSize > 0 {
		return inst.DataSize / 8
	}
	return 8
}

func (m *X86Machine) argSize(arg x86asm.Arg, memBytes int) int {
	if r, ok := arg.(x86asm.Reg); ok {
		if _, sz, _, ok := gprInfo(r); ok {
			return sz
		}
		return 2
	}
	if _, ok := arg.(x86asm.Mem); ok && memBytes > 0 {
		return memBytes
	}
	return 8
}

func (m *X86Machine) readArg(arg x86asm.Arg, size int) uint64 {
	switch a := arg.(type) {
	case x86asm.Reg:
		if a == x86asm.CS {
			return uint64(m.CS)
		}
		if idx, sz, hi, ok := gprInfo(a); ok {
			if hi {
				return (m.Regs[idx] >> 8) & 0xff
			}
			return maskSize(m.Regs[idx], sz)
		}
		return 0
	case x86asm.Imm:
		return maskSize(uint64(a), size)
	case x86asm.Mem:
		addr, err := m.effAddr(a)
		if err != nil {
			return 0
		}
		return m.readUint(addr, size)
	default:
		return 0
	}
}

func (m *X86Machine) readArgSignExtImm(arg x86asm.Arg, size int) uint64 {
	if imm, ok := arg.(x86asm.Imm); ok {
		return maskSize(uint64(int64(imm)), size)
	}
	return m.readArg(arg, size)
}

func (m *X86Machine) writeArg(arg x86asm.Arg, val uint64, size int) {
	switch a := arg.(type) {
	case x86asm.Reg:
		if idx, sz, hi, ok := gprInfo(a); ok {
			m.writeGPR(idx, sz, hi, val)
		}
	case x86asm.Mem:
		addr, err := m.effAddr(a)
		if err == nil {
			m.writeUint(addr, size, val)
		}
	}
}

func (m *X86Machine) writeGPR(idx, size int, hi bool, val uint64) {
	switch size {
	case 1:
		if hi {
			m.Regs[idx] = (m.Regs[idx] &^ 0xff00) | ((val & 0xff) << 8)
		} else {
			m.Regs[idx] = (m.Regs[idx] &^ 0xff) | (val & 0xff)
		}
	case 2:
		m.Regs[idx] = (m.Regs[idx] &^ 0xffff) | (val & 0xffff)
	case 4:
		// Writing a 32-bit GPR zero-extends into the full 64-bit register.
		m.Regs[idx] = uint64(uint32(val))
	default:
		m.Regs[idx] = val
	}
}

func maskSize(v uint64, size int) uint64 {
	switch size {
	case 1:
		return v & 0xff
	case 2:
		return v & 0xffff
	case 4:
		return v & 0xffffffff
	default:
		return v
	}
}

func signExtend(v uint64, size int) uint64 {
	switch size {
	case 1:
		return uint64(int64(int8(v)))
	case 2:
		return uint64(int64(int16(v)))
	case 4:
		return uint64(int64(int32(v)))
	default:
		return v
	}
}

func parityEven(b byte) bool {
	return bits.OnesCount8(b)%2 == 0
}

func (m *X86Machine) setFlagsZSP(res uint64, size int) {
	m.RFLAGS &^= x86FlagZF | x86FlagSF | x86FlagPF
	r := maskSize(res, size)
	if r == 0 {
		m.RFLAGS |= x86FlagZF
	}
	if r&(uint64(1)<<(size*8-1)) != 0 {
		m.RFLAGS |= x86FlagSF
	}
	if parityEven(byte(r)) {
		m.RFLAGS |= x86FlagPF
	}
}

func (m *X86Machine) setFlagsLogic(res uint64, size int) {
	m.RFLAGS &^= x86FlagCF | x86FlagOF
	m.setFlagsZSP(res, size)
}

func (m *X86Machine) addWithFlags(a, b, carry uint64, size int) uint64 {
	a = maskSize(a, size)
	b = maskSize(b, size)
	var sum uint64
	var cf bool
	if size == 8 {
		var c1, c2 uint64
		sum, c1 = bits.Add64(a, b, 0)
		sum, c2 = bits.Add64(sum, carry, 0)
		cf = c1 != 0 || c2 != 0
	} else {
		raw := a + b + carry
		sum = maskSize(raw, size)
		cf = (raw >> (size * 8)) != 0
	}
	sign := uint64(1) << (size*8 - 1)
	of := ((a ^ sum) & (b ^ sum) & sign) != 0
	m.RFLAGS &^= x86FlagCF | x86FlagOF
	if cf {
		m.RFLAGS |= x86FlagCF
	}
	if of {
		m.RFLAGS |= x86FlagOF
	}
	m.setFlagsZSP(sum, size)
	return sum
}

func (m *X86Machine) subWithFlags(a, b, borrow uint64, size int) uint64 {
	a = maskSize(a, size)
	b = maskSize(b, size)
	var diff uint64
	var cf bool
	if size == 8 {
		var b1, b2 uint64
		diff, b1 = bits.Sub64(a, b, 0)
		diff, b2 = bits.Sub64(diff, borrow, 0)
		cf = b1 != 0 || b2 != 0
	} else {
		raw := a - b - borrow
		diff = maskSize(raw, size)
		cf = a < b+borrow
	}
	sign := uint64(1) << (size*8 - 1)
	of := ((a ^ b) & (a ^ diff) & sign) != 0
	m.RFLAGS &^= x86FlagCF | x86FlagOF
	if cf {
		m.RFLAGS |= x86FlagCF
	}
	if of {
		m.RFLAGS |= x86FlagOF
	}
	m.setFlagsZSP(diff, size)
	return diff
}

func (m *X86Machine) cond(op x86asm.Op) bool {
	cf := m.RFLAGS&x86FlagCF != 0
	zf := m.RFLAGS&x86FlagZF != 0
	sf := m.RFLAGS&x86FlagSF != 0
	of := m.RFLAGS&x86FlagOF != 0
	pf := m.RFLAGS&x86FlagPF != 0
	switch op {
	case x86asm.JE, x86asm.CMOVE, x86asm.SETE:
		return zf
	case x86asm.JNE, x86asm.CMOVNE, x86asm.SETNE:
		return !zf
	case x86asm.JB, x86asm.CMOVB, x86asm.SETB:
		return cf
	case x86asm.JAE, x86asm.CMOVAE, x86asm.SETAE:
		return !cf
	case x86asm.JBE, x86asm.CMOVBE, x86asm.SETBE:
		return cf || zf
	case x86asm.JA, x86asm.CMOVA, x86asm.SETA:
		return !cf && !zf
	case x86asm.JL, x86asm.CMOVL, x86asm.SETL:
		return sf != of
	case x86asm.JGE, x86asm.CMOVGE, x86asm.SETGE:
		return sf == of
	case x86asm.JLE, x86asm.CMOVLE, x86asm.SETLE:
		return zf || (sf != of)
	case x86asm.JG, x86asm.CMOVG, x86asm.SETG:
		return !zf && (sf == of)
	case x86asm.JS, x86asm.CMOVS, x86asm.SETS:
		return sf
	case x86asm.JNS, x86asm.CMOVNS, x86asm.SETNS:
		return !sf
	case x86asm.JO, x86asm.CMOVO, x86asm.SETO:
		return of
	case x86asm.JNO, x86asm.CMOVNO, x86asm.SETNO:
		return !of
	case x86asm.JP, x86asm.CMOVP, x86asm.SETP:
		return pf
	case x86asm.JNP, x86asm.CMOVNP, x86asm.SETNP:
		return !pf
	}
	return false
}

func (m *X86Machine) execShift(inst x86asm.Inst) {
	sz := m.opSize(inst)
	mask := uint64(31)
	if sz == 8 {
		mask = 63
	}
	cnt := uint(1)
	if inst.Args[1] != nil {
		cnt = uint(m.readArg(inst.Args[1], 1) & mask)
	}
	val := maskSize(m.readArg(inst.Args[0], sz), sz)
	if cnt == 0 {
		return
	}
	w := uint(sz * 8)
	var res uint64
	var cf bool
	switch inst.Op {
	case x86asm.SHL:
		cf = (val>>(w-cnt))&1 != 0
		res = maskSize(val<<cnt, sz)
	case x86asm.SHR:
		cf = (val>>(cnt-1))&1 != 0
		res = val >> cnt
	case x86asm.SAR:
		sval := int64(signExtend(val, sz))
		cf = (uint64(sval)>>(cnt-1))&1 != 0
		res = maskSize(uint64(sval>>cnt), sz)
	case x86asm.ROL:
		r := cnt % w
		res = maskSize((val<<r)|(val>>(w-r)), sz)
		cf = res&1 != 0
	case x86asm.ROR:
		r := cnt % w
		res = maskSize((val>>r)|(val<<(w-r)), sz)
		cf = (res>>(w-1))&1 != 0
	}
	m.writeArg(inst.Args[0], res, sz)
	m.RFLAGS &^= x86FlagCF
	if cf {
		m.RFLAGS |= x86FlagCF
	}
	if inst.Op == x86asm.SHL || inst.Op == x86asm.SHR || inst.Op == x86asm.SAR {
		m.setFlagsZSP(res, sz)
	}
}

func (m *X86Machine) execIMul(inst x86asm.Inst) {
	sz := m.opSize(inst)
	if inst.Args[1] == nil {
		// 1-operand: RDX:RAX = RAX * src (signed)
		a := int64(signExtend(m.Regs[0], sz))
		b := int64(signExtend(m.readArg(inst.Args[0], sz), sz))
		if sz == 8 {
			hi, lo := signedMul64(a, b)
			m.Regs[0] = lo
			m.Regs[2] = hi
			ovf := (int64(lo) >> 63) != int64(hi)
			m.setMulFlags(ovf)
			return
		}
		prod := a * b
		m.writeGPR(0, sz, false, uint64(prod))
		m.writeGPR(2, sz, false, uint64(prod>>(sz*8)))
		ovf := signExtend(uint64(prod), sz) != uint64(prod)
		m.setMulFlags(ovf)
		return
	}
	var a, b int64
	if inst.Args[2] != nil {
		a = int64(signExtend(m.readArg(inst.Args[1], sz), sz))
		b = int64(signExtend(m.readArgSignExtImm(inst.Args[2], sz), sz))
	} else {
		a = int64(signExtend(m.readArg(inst.Args[0], sz), sz))
		b = int64(signExtend(m.readArg(inst.Args[1], sz), sz))
	}
	if sz == 8 {
		hi, lo := signedMul64(a, b)
		m.writeArg(inst.Args[0], lo, sz)
		m.setMulFlags((int64(lo) >> 63) != int64(hi))
		return
	}
	prod := a * b
	m.writeArg(inst.Args[0], uint64(prod), sz)
	m.setMulFlags(signExtend(uint64(prod), sz) != uint64(prod))
}

func signedMul64(a, b int64) (hi, lo uint64) {
	hi, lo = bits.Mul64(uint64(a), uint64(b))
	if a < 0 {
		hi -= uint64(b)
	}
	if b < 0 {
		hi -= uint64(a)
	}
	return hi, lo
}

func (m *X86Machine) execMul(inst x86asm.Inst) {
	sz := m.opSize(inst)
	a := maskSize(m.Regs[0], sz)
	b := maskSize(m.readArg(inst.Args[0], sz), sz)
	if sz == 8 {
		hi, lo := bits.Mul64(a, b)
		m.Regs[0] = lo
		m.Regs[2] = hi
		m.setMulFlags(hi != 0)
		return
	}
	prod := a * b
	hi := prod >> (sz * 8)
	m.writeGPR(0, sz, false, prod)
	m.writeGPR(2, sz, false, hi)
	m.setMulFlags(hi != 0)
}

func (m *X86Machine) setMulFlags(ovf bool) {
	m.RFLAGS &^= x86FlagCF | x86FlagOF
	if ovf {
		m.RFLAGS |= x86FlagCF | x86FlagOF
	}
}

func (m *X86Machine) execIDiv(inst x86asm.Inst) error {
	sz := m.opSize(inst)
	d := int64(signExtend(m.readArg(inst.Args[0], sz), sz))
	if d == 0 {
		m.Halted, m.ExitCode, m.Signal = true, 136, "SIGFPE"
		return nil
	}
	if sz == 8 {
		// Sign-extended 128-bit dividend RDX:RAX / d.
		lo := m.Regs[0]
		hi := m.Regs[2]
		negNum := int64(hi) < 0
		negDen := d < 0
		var uhi, ulo uint64 = hi, lo
		if negNum {
			ulo = ^ulo + 1
			uhi = ^uhi
			if ulo == 0 {
				uhi++
			}
		}
		ud := uint64(d)
		if negDen {
			ud = uint64(-d)
		}
		if uhi >= ud {
			m.Halted, m.ExitCode, m.Signal = true, 136, "SIGFPE"
			return nil
		}
		q, r := bits.Div64(uhi, ulo, ud)
		if negNum != negDen {
			q = uint64(-int64(q))
		}
		if negNum {
			r = uint64(-int64(r))
		}
		m.Regs[0] = q
		m.Regs[2] = r
		return nil
	}
	num := (int64(int32(m.Regs[2])) << 32) | int64(uint32(m.Regs[0]))
	q := num / d
	r := num % d
	m.writeGPR(0, sz, false, uint64(q))
	m.writeGPR(2, sz, false, uint64(r))
	return nil
}

func (m *X86Machine) execDiv(inst x86asm.Inst) error {
	sz := m.opSize(inst)
	d := maskSize(m.readArg(inst.Args[0], sz), sz)
	if d == 0 {
		m.Halted, m.ExitCode, m.Signal = true, 136, "SIGFPE"
		return nil
	}
	if sz == 8 {
		if m.Regs[2] >= d {
			m.Halted, m.ExitCode, m.Signal = true, 136, "SIGFPE"
			return nil
		}
		q, r := bits.Div64(m.Regs[2], m.Regs[0], d)
		m.Regs[0] = q
		m.Regs[2] = r
		return nil
	}
	num := (uint64(uint32(m.Regs[2])) << 32) | uint64(uint32(m.Regs[0]))
	m.writeGPR(0, sz, false, num/d)
	m.writeGPR(2, sz, false, num%d)
	return nil
}

func xmmIndex(arg x86asm.Arg) (int, bool) {
	r, ok := arg.(x86asm.Reg)
	if !ok {
		return 0, false
	}
	if r >= x86asm.X0 && r <= x86asm.X15 {
		return int(r - x86asm.X0), true
	}
	return 0, false
}

func (m *X86Machine) readXMMArg(arg x86asm.Arg) ([2]uint64, error) {
	if idx, ok := xmmIndex(arg); ok {
		return m.XMM[idx], nil
	}
	if mem, ok := arg.(x86asm.Mem); ok {
		addr, err := m.effAddr(mem)
		if err != nil {
			return [2]uint64{}, err
		}
		return m.readXMM(addr), nil
	}
	return [2]uint64{}, fmt.Errorf("x86emu: bad XMM src %v", arg)
}

func (m *X86Machine) writeXMMArg(arg x86asm.Arg, v [2]uint64) error {
	if idx, ok := xmmIndex(arg); ok {
		m.XMM[idx] = v
		return nil
	}
	if mem, ok := arg.(x86asm.Mem); ok {
		addr, err := m.effAddr(mem)
		if err != nil {
			return err
		}
		m.writeXMM(addr, v)
		return nil
	}
	return fmt.Errorf("x86emu: bad XMM dst %v", arg)
}

func (m *X86Machine) readXMMArg64(arg x86asm.Arg) (uint64, error) {
	if idx, ok := xmmIndex(arg); ok {
		return m.XMM[idx][0], nil
	}
	if mem, ok := arg.(x86asm.Mem); ok {
		addr, err := m.effAddr(mem)
		if err != nil {
			return 0, err
		}
		return m.readUint(addr, 8), nil
	}
	return m.readArg(arg, 8), nil
}

func (m *X86Machine) execMovQSD(inst x86asm.Inst) error {
	val, err := m.readXMMArg64(inst.Args[1])
	if err != nil {
		return err
	}
	if idx, ok := xmmIndex(inst.Args[0]); ok {
		if inst.Op == x86asm.MOVQ {
			m.XMM[idx] = [2]uint64{val, 0}
		} else {
			m.XMM[idx][0] = val
		}
		return nil
	}
	m.writeArg(inst.Args[0], val, 8)
	return nil
}

func (m *X86Machine) execFloatBin(inst x86asm.Inst) error {
	dst, ok := xmmIndex(inst.Args[0])
	if !ok {
		return fmt.Errorf("x86emu: %s bad dst %v", inst.Op, inst.Args[0])
	}
	srcBits, err := m.readXMMArg64(inst.Args[1])
	if err != nil {
		return err
	}
	a := math.Float64frombits(m.XMM[dst][0])
	b := math.Float64frombits(srcBits)
	var r float64
	switch inst.Op {
	case x86asm.ADDSD:
		r = a + b
	case x86asm.SUBSD:
		r = a - b
	case x86asm.MULSD:
		r = a * b
	case x86asm.DIVSD:
		r = a / b
	case x86asm.SQRTSD:
		r = math.Sqrt(b)
	case x86asm.MINSD:
		if a < b {
			r = a
		} else {
			r = b
		}
	case x86asm.MAXSD:
		if a > b {
			r = a
		} else {
			r = b
		}
	}
	m.XMM[dst][0] = math.Float64bits(r)
	return nil
}

func (m *X86Machine) execUcomisd(inst x86asm.Inst) error {
	lhs, err := m.readXMMArg64(inst.Args[0])
	if err != nil {
		return err
	}
	rhs, err := m.readXMMArg64(inst.Args[1])
	if err != nil {
		return err
	}
	a := math.Float64frombits(lhs)
	b := math.Float64frombits(rhs)
	m.RFLAGS &^= x86FlagZF | x86FlagPF | x86FlagCF | x86FlagOF | x86FlagSF
	switch {
	case math.IsNaN(a) || math.IsNaN(b):
		m.RFLAGS |= x86FlagZF | x86FlagPF | x86FlagCF
	case a == b:
		m.RFLAGS |= x86FlagZF
	case a < b:
		m.RFLAGS |= x86FlagCF
	}
	return nil
}

func (m *X86Machine) execXMMVecOp(inst x86asm.Inst) error {
	dst, ok := xmmIndex(inst.Args[0])
	if !ok {
		return fmt.Errorf("x86emu: %s bad dst %v", inst.Op, inst.Args[0])
	}
	src, err := m.readXMMArg(inst.Args[1])
	if err != nil {
		return err
	}
	a := m.XMM[dst]
	switch inst.Op {
	case x86asm.XORPD, x86asm.PXOR:
		m.XMM[dst] = [2]uint64{a[0] ^ src[0], a[1] ^ src[1]}
	case x86asm.ANDPD, x86asm.PAND:
		m.XMM[dst] = [2]uint64{a[0] & src[0], a[1] & src[1]}
	case x86asm.ORPD, x86asm.POR:
		m.XMM[dst] = [2]uint64{a[0] | src[0], a[1] | src[1]}
	case x86asm.PADDQ:
		m.XMM[dst] = [2]uint64{a[0] + src[0], a[1] + src[1]}
	case x86asm.PSUBQ:
		m.XMM[dst] = [2]uint64{a[0] - src[0], a[1] - src[1]}
	case x86asm.PUNPCKLQDQ:
		m.XMM[dst] = [2]uint64{a[0], src[0]}
	case x86asm.PMULUDQ:
		m.XMM[dst] = [2]uint64{
			uint64(uint32(a[0])) * uint64(uint32(src[0])),
			uint64(uint32(a[1])) * uint64(uint32(src[1])),
		}
	case x86asm.PCMPEQD:
		var out [2]uint64
		for lane := range 2 {
			var lo, hi uint32
			if uint32(a[lane]) == uint32(src[lane]) {
				lo = 0xffffffff
			}
			if uint32(a[lane]>>32) == uint32(src[lane]>>32) {
				hi = 0xffffffff
			}
			out[lane] = uint64(lo) | (uint64(hi) << 32)
		}
		m.XMM[dst] = out
	}
	return nil
}

func gprInfo(r x86asm.Reg) (idx, size int, hi bool, ok bool) {
	switch r {
	case x86asm.AL:
		return 0, 1, false, true
	case x86asm.CL:
		return 1, 1, false, true
	case x86asm.DL:
		return 2, 1, false, true
	case x86asm.BL:
		return 3, 1, false, true
	case x86asm.AH:
		return 0, 1, true, true
	case x86asm.CH:
		return 1, 1, true, true
	case x86asm.DH:
		return 2, 1, true, true
	case x86asm.BH:
		return 3, 1, true, true
	case x86asm.SPB:
		return 4, 1, false, true
	case x86asm.BPB:
		return 5, 1, false, true
	case x86asm.SIB:
		return 6, 1, false, true
	case x86asm.DIB:
		return 7, 1, false, true
	case x86asm.R8B:
		return 8, 1, false, true
	case x86asm.R9B:
		return 9, 1, false, true
	case x86asm.R10B:
		return 10, 1, false, true
	case x86asm.R11B:
		return 11, 1, false, true
	case x86asm.R12B:
		return 12, 1, false, true
	case x86asm.R13B:
		return 13, 1, false, true
	case x86asm.R14B:
		return 14, 1, false, true
	case x86asm.R15B:
		return 15, 1, false, true
	case x86asm.AX:
		return 0, 2, false, true
	case x86asm.CX:
		return 1, 2, false, true
	case x86asm.DX:
		return 2, 2, false, true
	case x86asm.BX:
		return 3, 2, false, true
	case x86asm.SP:
		return 4, 2, false, true
	case x86asm.BP:
		return 5, 2, false, true
	case x86asm.SI:
		return 6, 2, false, true
	case x86asm.DI:
		return 7, 2, false, true
	case x86asm.R8W:
		return 8, 2, false, true
	case x86asm.R9W:
		return 9, 2, false, true
	case x86asm.R10W:
		return 10, 2, false, true
	case x86asm.R11W:
		return 11, 2, false, true
	case x86asm.R12W:
		return 12, 2, false, true
	case x86asm.R13W:
		return 13, 2, false, true
	case x86asm.R14W:
		return 14, 2, false, true
	case x86asm.R15W:
		return 15, 2, false, true
	case x86asm.EAX:
		return 0, 4, false, true
	case x86asm.ECX:
		return 1, 4, false, true
	case x86asm.EDX:
		return 2, 4, false, true
	case x86asm.EBX:
		return 3, 4, false, true
	case x86asm.ESP:
		return 4, 4, false, true
	case x86asm.EBP:
		return 5, 4, false, true
	case x86asm.ESI:
		return 6, 4, false, true
	case x86asm.EDI:
		return 7, 4, false, true
	case x86asm.R8L:
		return 8, 4, false, true
	case x86asm.R9L:
		return 9, 4, false, true
	case x86asm.R10L:
		return 10, 4, false, true
	case x86asm.R11L:
		return 11, 4, false, true
	case x86asm.R12L:
		return 12, 4, false, true
	case x86asm.R13L:
		return 13, 4, false, true
	case x86asm.R14L:
		return 14, 4, false, true
	case x86asm.R15L:
		return 15, 4, false, true
	case x86asm.RAX:
		return 0, 8, false, true
	case x86asm.RCX:
		return 1, 8, false, true
	case x86asm.RDX:
		return 2, 8, false, true
	case x86asm.RBX:
		return 3, 8, false, true
	case x86asm.RSP:
		return 4, 8, false, true
	case x86asm.RBP:
		return 5, 8, false, true
	case x86asm.RSI:
		return 6, 8, false, true
	case x86asm.RDI:
		return 7, 8, false, true
	case x86asm.R8:
		return 8, 8, false, true
	case x86asm.R9:
		return 9, 8, false, true
	case x86asm.R10:
		return 10, 8, false, true
	case x86asm.R11:
		return 11, 8, false, true
	case x86asm.R12:
		return 12, 8, false, true
	case x86asm.R13:
		return 13, 8, false, true
	case x86asm.R14:
		return 14, 8, false, true
	case x86asm.R15:
		return 15, 8, false, true
	}
	return 0, 0, false, false
}

// RunFreestandingX86 loads and executes an x86_64-unknown-none-elf ELF image
// using the built-in x86-64 machine emulator (COM1 UART + isa-debug-exit).
func RunFreestandingX86(elfBytes []byte) (Outcome, error) {
	m := NewX86Machine()
	if err := m.LoadELF(elfBytes); err != nil {
		return Outcome{}, err
	}
	if err := m.Run(x86MaxSteps); err != nil {
		return Outcome{}, err
	}
	return Outcome{Exit: m.ExitCode, Stdout: m.Stdout.String(), Signal: m.Signal}, nil
}

// RunFreestandingX86Raw loads and executes a raw firmware binary (--image=bin)
// at X86FreestandingBase.
func RunFreestandingX86Raw(bin []byte) (Outcome, error) {
	m := NewX86Machine()
	if err := m.LoadRawImage(bin, X86FreestandingBase); err != nil {
		return Outcome{}, err
	}
	if err := m.Run(x86MaxSteps); err != nil {
		return Outcome{}, err
	}
	return Outcome{Exit: m.ExitCode, Stdout: m.Stdout.String(), Signal: m.Signal}, nil
}

// RunFreestandingX86Hex loads and executes an Intel HEX image (--image=hex).
func RunFreestandingX86Hex(hexData []byte) (Outcome, error) {
	m := NewX86Machine()
	if err := m.LoadIntelHex(hexData); err != nil {
		return Outcome{}, err
	}
	if err := m.Run(x86MaxSteps); err != nil {
		return Outcome{}, err
	}
	return Outcome{Exit: m.ExitCode, Stdout: m.Stdout.String(), Signal: m.Signal}, nil
}
