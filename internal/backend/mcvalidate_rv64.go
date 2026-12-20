package backend

import (
	"encoding/binary"
	"fmt"

	"golang.org/x/arch/riscv64/riscv64asm"
)

// Level-1 machine-code validation for RISC-V and eBPF (mcvalidate.go):
// every word decodes with an independent decoder (riscv64asm; for eBPF
// the instruction format of the kernel's ISA document, RFC 9669), and
// the branch and call targets feed checkMachineStructure.

// riscvMachineInst is a decoded RISC-V word: the lifter reads its
// encoding bits, the structural check its opcode.
type riscvMachineInst struct {
	Enc uint32
	Op  riscv64asm.Op
}

func (r riscvMachineInst) String() string {
	var word [4]byte
	binary.LittleEndian.PutUint32(word[:], r.Enc)
	inst, err := riscv64asm.Decode(word[:])
	if err != nil {
		return fmt.Sprintf("%#08x (%v)", r.Enc, err)
	}
	return riscv64asm.GNUSyntax(inst)
}

// riscvBranchOffset is the PC-relative offset of a branch or jal, read
// from the decoded operands (the last signed immediate).
func riscvBranchOffset(inst riscv64asm.Inst) (int, bool) {
	switch inst.Op {
	case riscv64asm.BEQ, riscv64asm.BNE, riscv64asm.BLT, riscv64asm.BGE, riscv64asm.BLTU, riscv64asm.BGEU, riscv64asm.JAL:
	default:
		return 0, false
	}
	for i := len(inst.Args) - 1; i >= 0; i-- {
		if imm, ok := inst.Args[i].(riscv64asm.Simm); ok {
			return int(imm.Imm), true
		}
	}
	return 0, false
}

// decodeRiscv decodes [start, end) as 4-byte words (the encoder emits no
// compressed instructions). An auipc ra followed by jalr ra is a call
// whose target the pair names, an auipc t1 followed by jalr zero, lo(t1)
// a tail jump to the pair's target; a jal x0 is an unconditional jump.
func (d *machineDecoder) decodeRiscv(code []byte, start, end int) ([]machineInst, error) {
	if (end-start)%4 != 0 {
		return nil, fmt.Errorf("%d trailing bytes at %#x", (end-start)%4, end-(end-start)%4)
	}
	out := d.insts[:0]
	for at := start; at < end; at += 4 {
		inst, err := riscv64asm.Decode(code[at : at+4])
		if err != nil {
			return nil, fmt.Errorf("undecodable word %#08x at %#x: %v", binary.LittleEndian.Uint32(code[at:]), at, err)
		}
		if inst.Len != 4 {
			return nil, fmt.Errorf("compressed instruction at %#x", at)
		}
		mi := machineInst{at: at, size: 4, rv: riscvMachineInst{Enc: inst.Enc, Op: inst.Op}}
		if rel, ok := riscvBranchOffset(inst); ok {
			mi.target, mi.hasTo = at+rel, true
			mi.jump = inst.Op == riscv64asm.JAL && inst.Enc>>7&31 == riscvZero
			mi.call = inst.Op == riscv64asm.JAL && inst.Enc>>7&31 == riscvRA
		}
		out = append(out, mi)
	}
	// Pair auipc ra, hi with the jalr ra, lo(ra) after it: a call; auipc
	// t1, hi with jalr zero, lo(t1): a tail jump.
	for i := 0; i+1 < len(out); i++ {
		hi, lo := out[i].rv.Enc, out[i+1].rv.Enc
		if hi&0x7f != riscvOpAUIPC || lo&0x707f != riscvOpJALR || lo>>15&31 != hi>>7&31 {
			continue
		}
		rel := int(int32(hi&0xfffff000)) + int(int32(lo)>>20)
		switch {
		case hi>>7&31 == riscvRA && lo>>7&31 == riscvRA:
			out[i].target, out[i].hasTo, out[i].call = out[i].at+rel, true, true
		case (rvRd(hi) == riscvT1 || rvRd(hi) == riscvT0) && rvRd(lo) == riscvZero:
			out[i].target, out[i].hasTo, out[i].jump = out[i].at+rel, true, true
		}
	}
	d.insts = out
	return out, nil
}

// decodeBPF decodes [start, end) as eBPF instructions: 8 bytes, 16 for
// lddw. Jumps target the instruction after them plus their offset;
// bpf-to-bpf calls (src_reg 1) plus their immediate.
func (d *machineDecoder) decodeBPF(code []byte, start, end int) ([]machineInst, error) {
	out := d.insts[:0]
	for at := start; at < end; {
		if at+8 > end {
			return nil, fmt.Errorf("%d trailing bytes at %#x", end-at, at)
		}
		op := code[at]
		mi := machineInst{at: at, size: 8}
		if op == bpfLDDW {
			if at+16 > end || code[at+8] != 0 {
				return nil, fmt.Errorf("truncated lddw at %#x", at)
			}
			mi.size = 16
		}
		mi.bpf = code[at : at+mi.size]
		if err := bpfCheckOpcode(op); err != nil {
			return nil, fmt.Errorf("%v at %#x", err, at)
		}
		off := int(int16(binary.LittleEndian.Uint16(code[at+2:])))
		imm := int(int32(binary.LittleEndian.Uint32(code[at+4:])))
		switch {
		case op == bpfCALL && code[at+1]>>4 == bpfPseudoCall:
			mi.target, mi.hasTo, mi.call = at+8*(1+imm), true, true
		case op == bpfCALL, op == bpfEXIT:
		case op&7 == 0x05 || op&7 == 0x06: // JMP / JMP32 class
			mi.target, mi.hasTo = at+8*(1+off), true
			mi.jump = op == bpfJA
		}
		out = append(out, mi)
		at += mi.size
	}
	d.insts = out
	return out, nil
}

// bpfCheckOpcode rejects opcodes outside the eBPF ISA's classes and
// operations (RFC 9669 §3–§5).
func bpfCheckOpcode(op byte) error {
	class := op & 7
	switch class {
	case 0x04, 0x07: // ALU, ALU64
		if code := op >> 4; code > 0xd {
			return fmt.Errorf("unknown ALU operation %#02x", op)
		}
	case 0x05, 0x06: // JMP, JMP32
		if code := op >> 4; code > 0xd {
			return fmt.Errorf("unknown jump %#02x", op)
		}
	case 0x00: // LD: only lddw
		if op != bpfLDDW {
			return fmt.Errorf("unknown load %#02x", op)
		}
	case 0x01, 0x02, 0x03: // LDX, ST, STX
		if mode := op & 0xe0; mode != 0x60 && !(class == 0x03 && mode == 0xc0) {
			return fmt.Errorf("unknown memory mode %#02x", op)
		}
	}
	return nil
}
