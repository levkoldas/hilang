package backend

import (
	"encoding/binary"
	"fmt"
)

// eBPF lifting (mclift.go): the instruction format of RFC 9669, read from
// the bytes decodeBPF checked. Register rn is lifted as color n; spill
// slot s is the doubleword at r10 − 8 − s; there is no prologue (the
// kernel keeps r6–r9 across calls and the frame is r10's).

// bpfLifter lifts one function's eBPF code.
type bpfLifter struct {
	fm      FuncMap
	rf      *regFile
	byStart map[int]*FuncMap
	temp    int
	liftOutput
}

func liftBPF(insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	l := &bpfLifter{fm: fm, rf: rf, byStart: starts, temp: liftTemp0}
	var locs []int
	if !fm.Entry {
		locs = rf.argLocs(nil, fm.Sig.Params)
	}
	ends := func(mi *machineInst) bool { return mi.bpf[0] == bpfEXIT || mi.hasTo && !mi.call }
	leaders, err := machineBlocks(insts, fm, ends)
	if err != nil {
		return nil, err
	}
	blocks, errs, err := liftedBlocks(insts, leaders, 0, &l.liftOutput, l.block)
	if err != nil {
		return nil, err
	}
	return liftedFunction(fm, locs, blocks, errs)
}

func (l *bpfLifter) copyOf(v Value) Value {
	if v.Kind == Immediate {
		return v
	}
	l.temp++
	t := regValue(l.temp)
	l.emit(Inst{Op: OpMov, Dst: t, A: v})
	return t
}

// fields decodes an instruction: opcode, registers, offset and the
// sign-extended immediate (lddw: the whole 64-bit constant).
func bpfFields(b []byte) (op byte, dst, src int, off int16, imm uint64) {
	op, dst, src = b[0], int(b[1]&0xf), int(b[1]>>4)
	off = int16(binary.LittleEndian.Uint16(b[2:]))
	imm = uint64(int64(int32(binary.LittleEndian.Uint32(b[4:]))))
	if op == bpfLDDW {
		imm = uint64(binary.LittleEndian.Uint32(b[4:])) | uint64(binary.LittleEndian.Uint32(b[12:]))<<32
	}
	return
}

// slot maps r10 + off to a spill slot.
func bpfSlot(off int16) (Value, error) {
	slot := -8 - int(off)
	if slot < 0 || slot%8 != 0 {
		return Value{}, fmt.Errorf("stack access at r10%+d", off)
	}
	return Value{Kind: StackSlot, ID: slot}, nil
}

// bpfALU maps the ALU64 operation codes (opcode & 0xf0, class 7) to MIR.
var bpfALU = map[byte]Opcode{
	bpfADD &^ 7: OpAdd, bpfSUB &^ 7: OpSub, bpfMUL &^ 7: OpMul, bpfOR &^ 7: OpOr,
	bpfAND &^ 7: OpAnd, bpfLSH &^ 7: OpShl, bpfXOR &^ 7: OpXor, bpfARSH &^ 7: OpSar,
}

// bpfJumps maps the JMP-class signed and equality conditions.
var bpfJumps = map[byte]Cond{
	bpfJEQ &^ 7: CondEq, bpfJNE &^ 7: CondNe, bpfJSGT &^ 7: CondGt, bpfJSGE &^ 7: CondGe,
	bpfJSLT &^ 7: CondLt, bpfJSLE &^ 7: CondLe,
}

// block emits one basic block's instructions and returns its terminator.
func (l *bpfLifter) block(insts []machineInst, next string) (Term, error) {
	for k := range insts {
		mi := &insts[k]
		op, dst, src, off, imm := bpfFields(mi.bpf)
		operand := immediate(imm)
		if op&bpfX != 0 {
			operand = regValue(src)
		}
		switch {
		case op == bpfEXIT:
			if l.fm.Entry {
				return Term{Kind: TermExit, Value: regValue(bpfR0)}, nil
			}
			return Term{Kind: TermReturn, Value: regValue(bpfR0)}, nil
		case op == bpfJA:
			return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
		case op == bpfCALL && mi.call:
			callee, ok := l.byStart[mi.target]
			if !ok {
				return Term{}, fmt.Errorf("call to %#x", mi.target)
			}
			args, err := liftCallArgs(l.rf, callee.Name, callee.Sig)
			if err != nil {
				return Term{}, err
			}
			l.emit(Inst{Op: OpCall, Dst: regValue(bpfR0), Target: callee.Name, Args: args})
		case op&7 == 0x05 && mi.hasTo:
			c, ok := bpfJumps[op&0xf0]
			if !ok || next == "" {
				return Term{}, fmt.Errorf("unsupported jump %#02x", op)
			}
			return Term{Kind: TermIf, Cmp: c, A: l.copyOf(regValue(dst)), B: l.copyOf(operand),
				Then: liftLabel(mi.target), Else: next}, nil
		case op == bpfLDDW:
			l.emit(Inst{Op: OpMov, Dst: regValue(dst), A: immediate(imm)})
		case op&^bpfX == bpfMOV:
			l.emit(Inst{Op: OpMov, Dst: regValue(dst), A: operand})
		case op == bpfLDXDW && src == bpfR10:
			s, err := bpfSlot(off)
			if err != nil {
				return Term{}, err
			}
			l.emit(Inst{Op: OpMov, Dst: regValue(dst), A: s})
		case op == bpfSTXDW && dst == bpfR10:
			s, err := bpfSlot(off)
			if err != nil {
				return Term{}, err
			}
			l.emit(Inst{Op: OpMov, Dst: s, A: regValue(src)})
		case op&7 == 0x07 && (op&0xf0 == bpfDIV&^7 || op&0xf0 == bpfMOD&^7) && off == 1:
			mop := OpDiv
			if op&0xf0 == bpfMOD&^7 {
				mop = OpMod
			}
			l.emit(Inst{Op: mop, Dst: regValue(dst), A: regValue(dst), B: operand})
		case op&7 == 0x07 && bpfALU[op&0xf0] != OpMov:
			if op&0xf0 == bpfLSH&^7 || op&0xf0 == bpfARSH&^7 {
				if op&bpfX == 0 {
					operand = immediate(imm & 63)
				}
			}
			l.emit(Inst{Op: bpfALU[op&0xf0], Dst: regValue(dst), A: regValue(dst), B: operand})
		default:
			return Term{}, fmt.Errorf("unsupported eBPF instruction %#02x", op)
		}
	}
	if next == "" {
		return Term{}, fmt.Errorf("falls off the function end")
	}
	return Term{Kind: TermBranch, Then: next}, nil
}
