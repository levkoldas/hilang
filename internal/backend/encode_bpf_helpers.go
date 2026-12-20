package backend

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"strconv"
	"strings"
)

// The expansions of std::bpf's runtime targets (bpf_program.go). Each is
// written for the kernel verifier:
//   - a helper's stack arguments (keys, values, formats, buffers) are
//     staged in the function's scratch words below its spill slots, fully
//     written before the call, so every byte the helper reads is
//     initialized;
//   - an operand needed after a helper call, which clobbers r1–r5, is
//     staged first and reloaded from the stack (a map pointer spills and
//     fills as a pointer);
//   - a map value is dereferenced only on the branch where the lookup's
//     result is compared non-null;
//   - a packet read adds an offset the code first bounds to 0..65535
//     (unsigned), then compares the end of the read with data_end and
//     reads through the compared pointer with a negative offset, so the
//     verifier sees the whole access inside the checked range.
//
// Registers: r0–r5 are free (the MIR call clobbers r0–r3, r4 and r5 are
// the encoder's scratch); operands live in r0–r3, r6–r9 or spill slots.

// bpfHelperScratch is the number of scratch words target's expansion
// stages.
func bpfHelperScratch(target string) int {
	switch {
	case target == bpfRuntimeLookup, target == bpfRuntimeUpdate:
		return 2
	case target == bpfRuntimeAdd:
		return 3
	case target == bpfRuntimeDelete, target == bpfRuntimeRingbuf, strings.HasPrefix(target, bpfRuntimePacket):
		return 1
	case strings.HasPrefix(target, bpfRuntimeTracePrint):
		return (len(target)-len(bpfRuntimeTracePrint))/2/8 + 1
	}
	return 0
}

// scratchOff is the r10 offset of scratch word i.
func (e *bpfEncoder) scratchOff(i int) int16 { return int16(-8 - e.scratch - 8*i) }

// stage stores op in scratch word i (through r5).
func (e *bpfEncoder) stage(op bpfOperand, i int) {
	e.emit(bpfSTXDW, bpfR10, e.intoReg(op, bpfR5), e.scratchOff(i), 0)
}

// unstage loads scratch word i into reg.
func (e *bpfEncoder) unstage(reg, i int) {
	e.emit(bpfLDXDW, reg, bpfR10, e.scratchOff(i), 0)
}

// scratchAddr sets reg to the address of scratch word i.
func (e *bpfEncoder) scratchAddr(reg, i int) {
	e.mov(reg, bpfR10)
	e.emit(bpfADD, reg, 0, 0, int32(e.scratchOff(i)))
}

// callHelper calls kernel helper id.
func (e *bpfEncoder) callHelper(id int32) { e.emit(bpfCALL, 0, 0, 0, id) }

// forward emits a jump with a forward offset patchJump fills in.
func (e *bpfEncoder) forward(op byte, dst, src int, imm int32) int {
	at := e.pos()
	e.emit(op, dst, src, 0, imm)
	return at
}

// helper expands a call of a std::bpf runtime target.
func (e *bpfEncoder) helper(inst Inst) error {
	ops := make([]bpfOperand, len(inst.Args))
	for i, a := range inst.Args {
		op, err := bpfValue(a)
		if err != nil {
			return err
		}
		ops[i] = op
	}
	arity := func(n int) error {
		if len(ops) != n {
			return fmt.Errorf("%s takes %d arguments, not %d", inst.Target, n, len(ops))
		}
		return nil
	}
	target := inst.Target
	var result int // the register holding the result
	switch {
	case strings.HasPrefix(target, bpfRuntimeMap):
		if err := arity(0); err != nil {
			return err
		}
		sym, err := e.mapSymbol(strings.TrimPrefix(target, bpfRuntimeMap))
		if err != nil {
			return err
		}
		e.maps = append(e.maps, bpfPatch{at: e.pos(), target: sym})
		e.emit(bpfLDDW, bpfR4, bpfPseudoMapFD, 0, 0)
		e.emit(0, 0, 0, 0, 0)
		result = bpfR4
	case target == bpfRuntimeLookup:
		if err := arity(3); err != nil {
			return err
		}
		e.stage(ops[2], 1)
		e.stage(ops[1], 0)
		if err := e.copy(bpfReg(bpfR1), ops[0]); err != nil {
			return err
		}
		e.scratchAddr(bpfR2, 0)
		e.callHelper(bpfHelperMapLookup)
		miss := e.forward(bpfJEQ, bpfR0, 0, 0)
		e.emit(bpfLDXDW, bpfR0, bpfR0, 0, 0)
		done := e.forward(bpfJA, 0, 0, 0)
		e.patchJump(miss)
		e.unstage(bpfR0, 1)
		e.patchJump(done)
		result = bpfR0
	case target == bpfRuntimeUpdate:
		if err := arity(4); err != nil {
			return err
		}
		e.stage(ops[1], 0)
		e.stage(ops[2], 1)
		if err := e.copy(bpfReg(bpfR4), ops[3]); err != nil {
			return err
		}
		if err := e.copy(bpfReg(bpfR1), ops[0]); err != nil {
			return err
		}
		e.scratchAddr(bpfR2, 0)
		e.scratchAddr(bpfR3, 1)
		e.callHelper(bpfHelperMapUpdate)
		result = bpfR0
	case target == bpfRuntimeDelete:
		if err := arity(2); err != nil {
			return err
		}
		e.stage(ops[1], 0)
		if err := e.copy(bpfReg(bpfR1), ops[0]); err != nil {
			return err
		}
		e.scratchAddr(bpfR2, 0)
		e.callHelper(bpfHelperMapDelete)
		result = bpfR0
	case target == bpfRuntimeAdd:
		if err := arity(3); err != nil {
			return err
		}
		e.mapAdd(ops)
		result = bpfR0
	case target == bpfRuntimeRingbuf:
		if err := arity(3); err != nil {
			return err
		}
		e.stage(ops[1], 0)
		if err := e.copy(bpfReg(bpfR4), ops[2]); err != nil {
			return err
		}
		if err := e.copy(bpfReg(bpfR1), ops[0]); err != nil {
			return err
		}
		e.scratchAddr(bpfR2, 0)
		e.movImm(bpfR3, 8)
		e.callHelper(bpfHelperRingbufOutput)
		result = bpfR0
	case target == bpfRuntimeKtime, target == bpfRuntimeCPU, target == bpfRuntimePidTgid, target == bpfRuntimePrandom:
		if err := arity(0); err != nil {
			return err
		}
		e.callHelper(map[string]int32{bpfRuntimeKtime: bpfHelperKtimeGetNs, bpfRuntimeCPU: bpfHelperSmpProcessor,
			bpfRuntimePidTgid: bpfHelperPidTgid, bpfRuntimePrandom: bpfHelperPrandomU32}[target])
		result = bpfR0
	case target == bpfRuntimeRedirect:
		if err := arity(2); err != nil {
			return err
		}
		if err := e.parallelMove([]bpfMove{{bpfReg(bpfR1), ops[0]}, {bpfReg(bpfR2), ops[1]}}, bpfR0); err != nil {
			return err
		}
		e.callHelper(bpfHelperRedirect)
		result = bpfR0
	case strings.HasPrefix(target, bpfRuntimeTracePrint):
		if err := arity(3); err != nil {
			return err
		}
		format, err := hex.DecodeString(strings.TrimPrefix(target, bpfRuntimeTracePrint))
		if err != nil || len(format)+1 > bpfMaxFormat {
			return fmt.Errorf("malformed trace_printk target %q", target)
		}
		if err := e.tracePrintk(format, ops); err != nil {
			return err
		}
		result = bpfR0
	case strings.HasPrefix(target, bpfRuntimeCtxLoad):
		if err := arity(1); err != nil {
			return err
		}
		var off, size uint64
		if _, err := fmt.Sscanf(strings.TrimPrefix(target, bpfRuntimeCtxLoad), "%d$%d", &off, &size); err != nil {
			return fmt.Errorf("malformed context load %q", target)
		}
		ctx := BPFNoContext
		if e.prog != nil {
			ctx = e.prog.Context
		}
		if ctx == BPFNoContext {
			return fmt.Errorf("Bpf.ctxLoad in a program without a context (its entry takes no std::bpf context)")
		}
		if err := checkCtxAccess(ctx, off, size); err != nil {
			return err
		}
		base := e.intoReg(ops[0], bpfR4)
		e.emit(bpfLoadOp[size], bpfR4, base, int16(off), 0)
		result = bpfR4
	case strings.HasPrefix(target, bpfRuntimePacket):
		if err := arity(2); err != nil {
			return err
		}
		size, err := strconv.ParseUint(strings.TrimPrefix(target, bpfRuntimePacket), 10, 8)
		if err != nil || bpfLoadOp[size] == 0 || size == 8 {
			return fmt.Errorf("malformed packet load %q", target)
		}
		if err := e.packetLoad(ops[0], ops[1], size); err != nil {
			return err
		}
		result = bpfR4
	default:
		return fmt.Errorf("unknown eBPF runtime target %q", target)
	}
	if inst.Dst.Kind == NoValue {
		return nil
	}
	dst, err := bpfValue(inst.Dst)
	if err != nil {
		return err
	}
	return e.copy(dst, bpfReg(result))
}

// mapSymbol is the symbol of the map declaration name.
func (e *bpfEncoder) mapSymbol(name string) (string, error) {
	if e.prog != nil {
		for _, m := range e.prog.Maps {
			if m.Name == name {
				return m.Symbol, nil
			}
		}
	}
	return "", fmt.Errorf("%s is not a map of the program", name)
}

// mapAdd adds ops[2] atomically to the value at key ops[1] of map ops[0],
// inserting it when absent (BPF_NOEXIST; when another CPU inserted the
// key first, the update fails with EEXIST and the add is retried on the
// value it inserted). r0 is 0 or a negated errno.
func (e *bpfEncoder) mapAdd(ops []bpfOperand) {
	const errExist = -17
	e.stage(ops[1], 0)
	e.stage(ops[2], 1)
	e.stage(ops[0], 2)
	lookupAndAdd := func() (miss, done int) {
		e.unstage(bpfR1, 2)
		e.scratchAddr(bpfR2, 0)
		e.callHelper(bpfHelperMapLookup)
		miss = e.forward(bpfJEQ, bpfR0, 0, 0)
		e.unstage(bpfR1, 1)
		e.emit(bpfAtomicAddDW, bpfR0, bpfR1, 0, 0)
		e.movImm(bpfR0, 0)
		return miss, e.forward(bpfJA, 0, 0, 0)
	}
	miss, done1 := lookupAndAdd()
	e.patchJump(miss)
	e.unstage(bpfR1, 2)
	e.scratchAddr(bpfR2, 0)
	e.scratchAddr(bpfR3, 1)
	e.movImm(bpfR4, 1) // BPF_NOEXIST
	e.callHelper(bpfHelperMapUpdate)
	done2 := e.forward(bpfJNE, bpfR0, 0, errExist)
	miss, done3 := lookupAndAdd()
	e.patchJump(miss)
	e.movImm(bpfR0, ^uint64(1)) // −ENOENT: deleted between the update and the retry
	for _, at := range []int{done1, done2, done3} {
		e.patchJump(at)
	}
}

// tracePrintk writes format (with its NUL) to the scratch words, lowest
// address first, and calls bpf_trace_printk(format, size, a, b, c).
func (e *bpfEncoder) tracePrintk(format []byte, ops []bpfOperand) error {
	text := append(append([]byte(nil), format...), 0)
	words := (len(text) + 7) / 8
	text = append(text, make([]byte, 8*words-len(text))...)
	for j := range words {
		e.movImm(bpfR5, binary.LittleEndian.Uint64(text[8*j:]))
		e.emit(bpfSTXDW, bpfR10, bpfR5, e.scratchOff(words-1-j), 0)
	}
	moves := []bpfMove{{bpfReg(bpfR3), ops[0]}, {bpfReg(bpfR4), ops[1]}, {bpfReg(bpfR5), ops[2]}}
	if err := e.parallelMove(moves, bpfR0); err != nil {
		return err
	}
	e.scratchAddr(bpfR1, words-1)
	e.movImm(bpfR2, uint64(len(format)+1))
	e.callHelper(bpfHelperTracePrintk)
	return nil
}

// packetLoad sets r4 to the big-endian number of size bytes at offset off
// of the packet of context ctx, or −1 when the packet ends before it or
// off is not in 0..65535.
func (e *bpfEncoder) packetLoad(ctx, off bpfOperand, size uint64) error {
	var kind BPFContext
	if e.prog != nil {
		kind = e.prog.Context
	}
	if kind != BPFXdp && kind != BPFSocket {
		return fmt.Errorf("Bpf.packetLoad needs an XDP program or a socket filter")
	}
	const maxOff = 0xffff // MAX_PACKET_OFF
	if off.kind == bpfImmOperand && off.imm > maxOff {
		e.movImm(bpfR4, ^uint64(0))
		return nil
	}
	var misses []int
	offReg := bpfR5
	if off.kind != bpfImmOperand {
		offReg = e.intoReg(off, bpfR5)
		misses = append(misses, e.forward(bpfJGT, offReg, 0, maxOff))
	}
	if kind == BPFXdp {
		// r4 = data + off + size, compared with data_end.
		if err := e.copy(bpfReg(bpfR4), ctx); err != nil {
			return err
		}
		e.emit(bpfLDXW, bpfR4, bpfR4, 0, 0)
		if off.kind == bpfImmOperand {
			e.emit(bpfADD, bpfR4, 0, 0, int32(off.imm))
		} else {
			e.emit(bpfADD|bpfX, bpfR4, offReg, 0, 0)
		}
		e.emit(bpfADD, bpfR4, 0, 0, int32(size))
		if err := e.copy(bpfReg(bpfR5), ctx); err != nil {
			return err
		}
		e.emit(bpfLDXW, bpfR5, bpfR5, 4, 0)
		misses = append(misses, e.forward(bpfJGT|bpfX, bpfR4, bpfR5, 0))
		e.emit(bpfLoadOp[size], bpfR4, bpfR4, -int16(size), 0)
	} else {
		// bpf_skb_load_bytes(skb, off, scratch, size) < 0 past the end.
		if err := e.parallelMove([]bpfMove{{bpfReg(bpfR1), ctx}, {bpfReg(bpfR2), off}}, bpfR0); err != nil {
			return err
		}
		e.scratchAddr(bpfR3, 0)
		e.movImm(bpfR4, size)
		e.callHelper(bpfHelperSkbLoadBytes)
		misses = append(misses, e.forward(bpfJSLT, bpfR0, 0, 0))
		e.emit(bpfLoadOp[size], bpfR4, bpfR10, e.scratchOff(0), 0)
	}
	if size > 1 {
		e.emit(bpfToBE, bpfR4, 0, 0, int32(8*size))
	}
	done := e.forward(bpfJA, 0, 0, 0)
	for _, at := range misses {
		e.patchJump(at)
	}
	e.movImm(bpfR4, ^uint64(0))
	e.patchJump(done)
	return nil
}
