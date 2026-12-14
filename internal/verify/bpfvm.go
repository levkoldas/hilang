package verify

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// RFC 9669 eBPF opcodes supported by the static verifier and VM.
const (
	bpfSrcK  = 0x00
	bpfSrcX  = 0x08
	bpfClass = 0x07

	bpfClsLD    = 0x00
	bpfClsLDX   = 0x01
	bpfClsST    = 0x02
	bpfClsSTX   = 0x03
	bpfClsALU   = 0x04
	bpfClsJMP   = 0x05
	bpfClsJMP32 = 0x06
	bpfClsALU64 = 0x07

	bpfOpADD  = 0x00
	bpfOpSUB  = 0x10
	bpfOpMUL  = 0x20
	bpfOpDIV  = 0x30
	bpfOpOR   = 0x40
	bpfOpAND  = 0x50
	bpfOpLSH  = 0x60
	bpfOpRSH  = 0x70
	bpfOpNEG  = 0x80
	bpfOpMOD  = 0x90
	bpfOpXOR  = 0xa0
	bpfOpMOV  = 0xb0
	bpfOpARSH = 0xc0

	bpfJmpJA   = 0x00
	bpfJmpJEQ  = 0x10
	bpfJmpJGT  = 0x20
	bpfJmpJGE  = 0x30
	bpfJmpJSET = 0x40
	bpfJmpJNE  = 0x50
	bpfJmpJSGT = 0x60
	bpfJmpJSGE = 0x70
	bpfJmpCALL = 0x80
	bpfJmpEXIT = 0x90
	bpfJmpJLT  = 0xa0
	bpfJmpJLE  = 0xb0
	bpfJmpJSLT = 0xc0
	bpfJmpJSLE = 0xd0

	bpfSizeW  = 0x00
	bpfSizeH  = 0x08
	bpfSizeB  = 0x10
	bpfSizeDW = 0x18

	bpfModeIMM = 0x00
	bpfModeMEM = 0x60

	bpfPseudoCallSrc = 1
	bpfStackBytes    = 512
	bpfMaxFrames     = 64
	bpfMaxInsns      = 1_000_000
	bpfMaxSteps      = 10_000_000
)

type bpfInsn struct {
	op  byte
	dst byte
	src byte
	off int16
	imm int32
}

func decodeBPF(code []byte) ([]bpfInsn, error) {
	if len(code) == 0 || len(code)%8 != 0 {
		return nil, fmt.Errorf("bpf: invalid code length %d (must be positive multiple of 8)", len(code))
	}
	n := len(code) / 8
	if n > bpfMaxInsns {
		return nil, fmt.Errorf("bpf: program has %d instructions (limit %d)", n, bpfMaxInsns)
	}
	insns := make([]bpfInsn, n)
	for i := range n {
		at := i * 8
		insns[i] = bpfInsn{
			op:  code[at],
			dst: code[at+1] & 0x0f,
			src: (code[at+1] >> 4) & 0x0f,
			off: int16(binary.LittleEndian.Uint16(code[at+2:])),
			imm: int32(binary.LittleEndian.Uint32(code[at+4:])),
		}
	}
	return insns, nil
}

// VerifyBPF statically verifies an RFC 9669 eBPF instruction stream: valid
// opcodes and register indices, read-only r10, in-bounds 512-byte stack slots,
// valid jump/call targets on instruction boundaries, and proper LDDW pairing.
func VerifyBPF(code []byte) error {
	insns, err := decodeBPF(code)
	if err != nil {
		return err
	}
	n := len(insns)
	// Mark valid instruction start PCs (second word of LDDW is not a valid target).
	validPC := make([]bool, n)
	for i := 0; i < n; i++ {
		validPC[i] = true
		if insns[i].op == (bpfClsLD | bpfSizeDW | bpfModeIMM) {
			if i+1 >= n {
				return fmt.Errorf("bpf verify: pc %d: truncated LDDW", i)
			}
			if insns[i+1].op != 0 || insns[i+1].dst != 0 || insns[i+1].src != 0 || insns[i+1].off != 0 {
				return fmt.Errorf("bpf verify: pc %d: malformed LDDW second word", i+1)
			}
			i++
		}
	}
	for pc := 0; pc < n; pc++ {
		if !validPC[pc] {
			continue
		}
		in := insns[pc]
		if in.dst > 10 || in.src > 10 {
			return fmt.Errorf("bpf verify: pc %d: register out of range (dst=r%d src=r%d)", pc, in.dst, in.src)
		}
		cls := in.op & bpfClass
		switch cls {
		case bpfClsLD:
			if in.op != (bpfClsLD | bpfSizeDW | bpfModeIMM) {
				return fmt.Errorf("bpf verify: pc %d: unsupported LD opcode %#02x", pc, in.op)
			}
			if in.dst == 10 {
				return fmt.Errorf("bpf verify: pc %d: write to read-only r10", pc)
			}
		case bpfClsLDX:
			if in.dst == 10 {
				return fmt.Errorf("bpf verify: pc %d: write to read-only r10", pc)
			}
			if in.op&0xe0 != bpfModeMEM {
				return fmt.Errorf("bpf verify: pc %d: unsupported LDX mode %#02x", pc, in.op)
			}
			sz := bpfAccessSize(in.op)
			if sz == 0 {
				return fmt.Errorf("bpf verify: pc %d: invalid LDX size %#02x", pc, in.op)
			}
			if in.src == 10 {
				if err := checkBPFStackOffset(pc, int(in.off), sz); err != nil {
					return err
				}
			}
		case bpfClsSTX:
			if in.op&0xe0 != bpfModeMEM {
				return fmt.Errorf("bpf verify: pc %d: unsupported STX mode %#02x", pc, in.op)
			}
			sz := bpfAccessSize(in.op)
			if sz == 0 {
				return fmt.Errorf("bpf verify: pc %d: invalid STX size %#02x", pc, in.op)
			}
			if in.dst == 10 {
				if err := checkBPFStackOffset(pc, int(in.off), sz); err != nil {
					return err
				}
			}
		case bpfClsALU, bpfClsALU64:
			if in.dst == 10 {
				return fmt.Errorf("bpf verify: pc %d: write to read-only r10", pc)
			}
			op := in.op & 0xf0
			switch op {
			case bpfOpADD, bpfOpSUB, bpfOpMUL, bpfOpOR, bpfOpAND, bpfOpLSH, bpfOpRSH, bpfOpNEG, bpfOpXOR, bpfOpMOV, bpfOpARSH:
				if in.off != 0 {
					return fmt.Errorf("bpf verify: pc %d: unexpected ALU offset %d", pc, in.off)
				}
			case bpfOpDIV, bpfOpMOD:
				if in.off != 0 && in.off != 1 {
					return fmt.Errorf("bpf verify: pc %d: invalid DIV/MOD offset %d", pc, in.off)
				}
			default:
				return fmt.Errorf("bpf verify: pc %d: unsupported ALU op %#02x", pc, in.op)
			}
		case bpfClsJMP, bpfClsJMP32:
			op := in.op & 0xf0
			switch op {
			case bpfJmpEXIT:
				if cls != bpfClsJMP || in.dst != 0 || in.src != 0 || in.off != 0 || in.imm != 0 {
					return fmt.Errorf("bpf verify: pc %d: malformed EXIT", pc)
				}
			case bpfJmpCALL:
				if cls != bpfClsJMP || in.src != bpfPseudoCallSrc {
					return fmt.Errorf("bpf verify: pc %d: unsupported external helper call %d", pc, in.imm)
				}
				target := pc + 1 + int(in.imm)
				if target < 0 || target >= n || !validPC[target] {
					return fmt.Errorf("bpf verify: pc %d: call target %d out of bounds", pc, target)
				}
			case bpfJmpJA:
				target := pc + 1 + int(in.off)
				if target < 0 || target >= n || !validPC[target] {
					return fmt.Errorf("bpf verify: pc %d: jump target %d out of bounds", pc, target)
				}
			case bpfJmpJEQ, bpfJmpJGT, bpfJmpJGE, bpfJmpJSET, bpfJmpJNE, bpfJmpJSGT, bpfJmpJSGE, bpfJmpJLT, bpfJmpJLE, bpfJmpJSLT, bpfJmpJSLE:
				target := pc + 1 + int(in.off)
				if target < 0 || target >= n || !validPC[target] {
					return fmt.Errorf("bpf verify: pc %d: branch target %d out of bounds", pc, target)
				}
			default:
				return fmt.Errorf("bpf verify: pc %d: unsupported JMP op %#02x", pc, in.op)
			}
		default:
			return fmt.Errorf("bpf verify: pc %d: unsupported opcode %#02x", pc, in.op)
		}
		// Last instruction must not fall through off the end of the program.
		if pc == n-1 && in.op != (bpfClsJMP|bpfJmpEXIT) && in.op != (bpfClsJMP|bpfJmpJA) {
			return fmt.Errorf("bpf verify: pc %d: program falls off end without EXIT or JA", pc)
		}
	}
	return nil
}

func bpfAccessSize(op byte) int {
	switch op & 0x18 {
	case bpfSizeB:
		return 1
	case bpfSizeH:
		return 2
	case bpfSizeW:
		return 4
	case bpfSizeDW:
		return 8
	default:
		return 0
	}
}

func checkBPFStackOffset(pc, off, sz int) error {
	if off >= 0 || off < -bpfStackBytes || off+sz > 0 {
		return fmt.Errorf("bpf verify: pc %d: stack access [%d..%d) outside [-%d, 0)", pc, off, off+sz, bpfStackBytes)
	}
	if off%sz != 0 {
		return fmt.Errorf("bpf verify: pc %d: unaligned %d-byte stack access at %d", pc, sz, off)
	}
	return nil
}

// RunBPFRaw extracts .text from an EM_BPF ELF object, statically verifies it
// under RFC 9669 rules, executes it with optional arguments in r1..r5, and
// returns the 64-bit return value in r0.
func RunBPFRaw(elfBytes []byte, args ...uint64) (uint64, error) {
	f, err := elf.NewFile(bytes.NewReader(elfBytes))
	if err != nil {
		return 0, fmt.Errorf("bpf elf: %w", err)
	}
	if f.Machine != elf.EM_BPF {
		return 0, fmt.Errorf("bpf elf: machine %s is not EM_BPF", f.Machine)
	}
	text := f.Section(".text")
	if text == nil {
		return 0, errors.New("bpf elf: missing .text section")
	}
	code, err := text.Data()
	if err != nil {
		return 0, fmt.Errorf("bpf elf: read .text: %w", err)
	}
	if err := VerifyBPF(code); err != nil {
		return 0, err
	}
	insns, err := decodeBPF(code)
	if err != nil {
		return 0, err
	}
	return execBPF(insns, args...)
}

// RunBPF verifies and runs an EM_BPF ELF object and returns its Outcome (with
// exit code equal to r0 & 0xff, matching POSIX exit status semantics).
func RunBPF(elfBytes []byte, args ...uint64) (Outcome, error) {
	v, err := RunBPFRaw(elfBytes, args...)
	if err != nil {
		return Outcome{}, err
	}
	return Outcome{Exit: int(v & 0xff)}, nil
}

type bpfFrame struct {
	retPC int
	saved [4]uint64 // r6..r9
	stack [bpfStackBytes]byte
}

func execBPF(insns []bpfInsn, args ...uint64) (uint64, error) {
	var regs [11]uint64
	for i := 0; i < len(args) && i < 5; i++ {
		regs[1+i] = args[i]
	}
	// Each frame's r10 is frameBase + bpfStackBytes.
	frames := make([]bpfFrame, 1, 8)
	const frameBase = uint64(0x10000)
	regs[10] = frameBase + bpfStackBytes

	pc := 0
	for steps := 0; steps < bpfMaxSteps; steps++ {
		if pc < 0 || pc >= len(insns) {
			return 0, fmt.Errorf("bpf exec: pc %d out of bounds", pc)
		}
		in := insns[pc]
		cls := in.op & bpfClass
		switch cls {
		case bpfClsLD:
			lo := uint64(uint32(in.imm))
			hi := uint64(uint32(insns[pc+1].imm))
			regs[in.dst] = lo | (hi << 32)
			pc += 2
		case bpfClsLDX:
			addr := uint64(int64(regs[in.src]) + int64(in.off))
			sz := bpfAccessSize(in.op)
			val, err := bpfReadStack(&frames[len(frames)-1].stack, frameBase, addr, sz)
			if err != nil {
				return 0, fmt.Errorf("bpf exec pc %d: %w", pc, err)
			}
			regs[in.dst] = val
			pc++
		case bpfClsSTX:
			addr := uint64(int64(regs[in.dst]) + int64(in.off))
			sz := bpfAccessSize(in.op)
			if err := bpfWriteStack(&frames[len(frames)-1].stack, frameBase, addr, sz, regs[in.src]); err != nil {
				return 0, fmt.Errorf("bpf exec pc %d: %w", pc, err)
			}
			pc++
		case bpfClsALU64:
			srcVal := uint64(int64(in.imm))
			if in.op&bpfSrcX != 0 {
				srcVal = regs[in.src]
			}
			res, err := bpfALU64(in.op&0xf0, in.off, regs[in.dst], srcVal)
			if err != nil {
				return 0, fmt.Errorf("bpf exec pc %d: %w", pc, err)
			}
			regs[in.dst] = res
			pc++
		case bpfClsALU:
			srcVal := uint32(in.imm)
			if in.op&bpfSrcX != 0 {
				srcVal = uint32(regs[in.src])
			}
			res, err := bpfALU32(in.op&0xf0, in.off, uint32(regs[in.dst]), srcVal)
			if err != nil {
				return 0, fmt.Errorf("bpf exec pc %d: %w", pc, err)
			}
			regs[in.dst] = uint64(res)
			pc++
		case bpfClsJMP, bpfClsJMP32:
			op := in.op & 0xf0
			switch op {
			case bpfJmpEXIT:
				if len(frames) == 1 {
					return regs[0], nil
				}
				top := frames[len(frames)-1]
				frames = frames[:len(frames)-1]
				regs[6], regs[7], regs[8], regs[9] = top.saved[0], top.saved[1], top.saved[2], top.saved[3]
				regs[10] = frameBase + bpfStackBytes
				pc = top.retPC
			case bpfJmpCALL:
				if len(frames) >= bpfMaxFrames {
					return 0, fmt.Errorf("bpf exec pc %d: call stack overflow (%d frames)", pc, bpfMaxFrames)
				}
				frames = append(frames, bpfFrame{
					retPC: pc + 1,
					saved: [4]uint64{regs[6], regs[7], regs[8], regs[9]},
				})
				regs[10] = frameBase + bpfStackBytes
				pc = pc + 1 + int(in.imm)
			case bpfJmpJA:
				pc = pc + 1 + int(in.off)
			default:
				var lhs, rhs uint64
				if cls == bpfClsJMP32 {
					lhs = uint64(uint32(regs[in.dst]))
					if in.op&bpfSrcX != 0 {
						rhs = uint64(uint32(regs[in.src]))
					} else {
						rhs = uint64(uint32(in.imm))
					}
				} else {
					lhs = regs[in.dst]
					if in.op&bpfSrcX != 0 {
						rhs = regs[in.src]
					} else {
						rhs = uint64(int64(in.imm))
					}
				}
				if bpfCond(op, cls == bpfClsJMP32, lhs, rhs) {
					pc = pc + 1 + int(in.off)
				} else {
					pc++
				}
			}
		default:
			return 0, fmt.Errorf("bpf exec pc %d: unsupported opcode %#02x", pc, in.op)
		}
	}
	return 0, fmt.Errorf("bpf exec: exceeded %d instruction limit", bpfMaxSteps)
}

func bpfReadStack(stack *[bpfStackBytes]byte, base, addr uint64, sz int) (uint64, error) {
	if addr < base || addr+uint64(sz) > base+bpfStackBytes {
		return 0, fmt.Errorf("stack read %#x (size %d) out of bounds", addr, sz)
	}
	off := int(addr - base)
	switch sz {
	case 1:
		return uint64(stack[off]), nil
	case 2:
		return uint64(binary.LittleEndian.Uint16(stack[off:])), nil
	case 4:
		return uint64(binary.LittleEndian.Uint32(stack[off:])), nil
	case 8:
		return binary.LittleEndian.Uint64(stack[off:]), nil
	default:
		return 0, fmt.Errorf("invalid stack read size %d", sz)
	}
}

func bpfWriteStack(stack *[bpfStackBytes]byte, base, addr uint64, sz int, val uint64) error {
	if addr < base || addr+uint64(sz) > base+bpfStackBytes {
		return fmt.Errorf("stack write %#x (size %d) out of bounds", addr, sz)
	}
	off := int(addr - base)
	switch sz {
	case 1:
		stack[off] = byte(val)
	case 2:
		binary.LittleEndian.PutUint16(stack[off:], uint16(val))
	case 4:
		binary.LittleEndian.PutUint32(stack[off:], uint32(val))
	case 8:
		binary.LittleEndian.PutUint64(stack[off:], val)
	default:
		return fmt.Errorf("invalid stack write size %d", sz)
	}
	return nil
}

func bpfALU64(op byte, off int16, dst, src uint64) (uint64, error) {
	switch op {
	case bpfOpADD:
		return dst + src, nil
	case bpfOpSUB:
		return dst - src, nil
	case bpfOpMUL:
		return dst * src, nil
	case bpfOpDIV:
		if src == 0 {
			return 0, nil // RFC 9669 §4.1: DIV by 0 yields 0
		}
		if off == 1 {
			if int64(dst) == math.MinInt64 && int64(src) == -1 {
				return uint64(1) << 63, nil
			}
			return uint64(int64(dst) / int64(src)), nil
		}
		return dst / src, nil
	case bpfOpMOD:
		if src == 0 {
			return dst, nil // RFC 9669 §4.1: MOD by 0 yields dst
		}
		if off == 1 {
			if int64(dst) == math.MinInt64 && int64(src) == -1 {
				return 0, nil
			}
			return uint64(int64(dst) % int64(src)), nil
		}
		return dst % src, nil
	case bpfOpOR:
		return dst | src, nil
	case bpfOpAND:
		return dst & src, nil
	case bpfOpLSH:
		return dst << (src & 63), nil
	case bpfOpRSH:
		return dst >> (src & 63), nil
	case bpfOpARSH:
		return uint64(int64(dst) >> (src & 63)), nil
	case bpfOpXOR:
		return dst ^ src, nil
	case bpfOpMOV:
		return src, nil
	case bpfOpNEG:
		return uint64(-int64(dst)), nil
	default:
		return 0, fmt.Errorf("unsupported ALU64 op %#02x", op)
	}
}

func bpfALU32(op byte, off int16, dst, src uint32) (uint32, error) {
	switch op {
	case bpfOpADD:
		return dst + src, nil
	case bpfOpSUB:
		return dst - src, nil
	case bpfOpMUL:
		return dst * src, nil
	case bpfOpDIV:
		if src == 0 {
			return 0, nil
		}
		if off == 1 {
			if int32(dst) == math.MinInt32 && int32(src) == -1 {
				return uint32(1) << 31, nil
			}
			return uint32(int32(dst) / int32(src)), nil
		}
		return dst / src, nil
	case bpfOpMOD:
		if src == 0 {
			return dst, nil
		}
		if off == 1 {
			if int32(dst) == math.MinInt32 && int32(src) == -1 {
				return 0, nil
			}
			return uint32(int32(dst) % int32(src)), nil
		}
		return dst % src, nil
	case bpfOpOR:
		return dst | src, nil
	case bpfOpAND:
		return dst & src, nil
	case bpfOpLSH:
		return dst << (src & 31), nil
	case bpfOpRSH:
		return dst >> (src & 31), nil
	case bpfOpARSH:
		return uint32(int32(dst) >> (src & 31)), nil
	case bpfOpXOR:
		return dst ^ src, nil
	case bpfOpMOV:
		return src, nil
	case bpfOpNEG:
		return uint32(-int32(dst)), nil
	default:
		return 0, fmt.Errorf("unsupported ALU32 op %#02x", op)
	}
}

func bpfCond(op byte, is32 bool, lhs, rhs uint64) bool {
	if is32 {
		l, r := uint32(lhs), uint32(rhs)
		switch op {
		case bpfJmpJEQ:
			return l == r
		case bpfJmpJNE:
			return l != r
		case bpfJmpJGT:
			return l > r
		case bpfJmpJGE:
			return l >= r
		case bpfJmpJLT:
			return l < r
		case bpfJmpJLE:
			return l <= r
		case bpfJmpJSET:
			return (l & r) != 0
		case bpfJmpJSGT:
			return int32(l) > int32(r)
		case bpfJmpJSGE:
			return int32(l) >= int32(r)
		case bpfJmpJSLT:
			return int32(l) < int32(r)
		case bpfJmpJSLE:
			return int32(l) <= int32(r)
		}
		return false
	}
	switch op {
	case bpfJmpJEQ:
		return lhs == rhs
	case bpfJmpJNE:
		return lhs != rhs
	case bpfJmpJGT:
		return lhs > rhs
	case bpfJmpJGE:
		return lhs >= rhs
	case bpfJmpJLT:
		return lhs < rhs
	case bpfJmpJLE:
		return lhs <= rhs
	case bpfJmpJSET:
		return (lhs & rhs) != 0
	case bpfJmpJSGT:
		return int64(lhs) > int64(rhs)
	case bpfJmpJSGE:
		return int64(lhs) >= int64(rhs)
	case bpfJmpJSLT:
		return int64(lhs) < int64(rhs)
	case bpfJmpJSLE:
		return int64(lhs) <= int64(rhs)
	}
	return false
}
