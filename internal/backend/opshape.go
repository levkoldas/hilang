package backend

import "fmt"

// operand is the set of value kinds an instruction field may hold.
type operand uint8

const (
	opdNone operand = 0 // the field must be NoValue
	opdReg  operand = 1 << (iota - 1)
	opdImm
	opdSlot // StackSlot: LIR only, OR-ed into every register position
	opdOpt  // the field may also be NoValue
)

const opdVal = opdReg | opdImm

// Argument-count rules of opShape.args.
const (
	argsNone    = -1
	argsAny     = -2
	argsAtLeast = -3 // at least 2
)

type targetRule uint8

const (
	targetNone targetRule = iota
	targetFunc
	targetSys
	targetAtomic
	targetVector
	targetData
	targetSig   // a signature's text (sigText)
	targetFence // "" or fenceIO
)

// opShape is the operand shape of one opcode, taken from the opcode
// documentation in types.go.
type opShape struct {
	dst        operand
	a, b, c, d operand
	args       int
	target     targetRule
	cmp        bool // Cmp may be other than CondNZ (OpSelect only)
	mirOnly    bool // expanded before register allocation
}

var (
	shapeBinary = opShape{dst: opdReg, a: opdVal, b: opdVal, args: argsNone}
	shapeUnary  = opShape{dst: opdReg, a: opdVal, args: argsNone}
)

var opShapes = [...]opShape{
	OpMov: shapeUnary, OpAdd: shapeBinary, OpSub: shapeBinary, OpMul: shapeBinary, OpMulHi: shapeBinary, OpUMulHi: shapeBinary,
	OpDiv: shapeBinary, OpMod: shapeBinary, OpAnd: shapeBinary, OpOr: shapeBinary, OpXor: shapeBinary,
	OpShl: shapeBinary, OpSar: shapeBinary,
	OpSetEq: shapeBinary, OpSetNe: shapeBinary, OpSetLt: shapeBinary, OpSetLe: shapeBinary, OpSetGt: shapeBinary, OpSetGe: shapeBinary,
	OpSelect:      {dst: opdReg, a: opdVal, b: opdVal | opdOpt, c: opdVal, d: opdVal, args: argsNone, cmp: true},
	OpCall:        {dst: opdReg | opdOpt, args: argsAny, target: targetFunc},
	OpArgv:        {dst: opdReg, args: argsNone},
	OpLoadParam:   {dst: opdReg, b: opdImm, args: argsNone},
	OpPhi:         {dst: opdReg, args: argsNone},
	OpAlloc:       shapeUnary,
	OpLoad:        shapeBinary,
	OpStore:       {a: opdVal, b: opdVal, c: opdVal, args: argsNone},
	OpHeapMark:    {dst: opdReg, args: argsNone},
	OpHeapReset:   {a: opdVal, args: argsNone},
	OpStoreByte:   {a: opdVal, b: opdVal, c: opdVal, args: argsNone},
	OpLoadByte:    shapeBinary,
	OpSys:         {dst: opdReg | opdOpt, args: argsAny, target: targetSys},
	OpProfileBase: {dst: opdReg, args: argsNone},
	OpAtomic:      {dst: opdReg | opdOpt, args: argsAtLeast, target: targetAtomic},
	OpSpawn:       {args: 1, target: targetFunc},
	OpJoin:        {dst: opdReg | opdOpt, args: 1},
	OpFence:       {args: argsNone, target: targetFence},
	OpVector:      {dst: opdReg | opdOpt, a: opdVal | opdOpt, b: opdVal | opdOpt, c: opdVal | opdOpt, d: opdVal, args: argsAny, target: targetVector},
	OpFAdd:        shapeBinary, OpFSub: shapeBinary, OpFMul: shapeBinary, OpFDiv: shapeBinary, OpFSqrt: shapeUnary,
	OpFEq: shapeBinary, OpFNe: shapeBinary, OpFLt: shapeBinary, OpFLe: shapeBinary,
	OpIntToFloat: shapeUnary, OpFloatToInt: shapeUnary,
	OpPopcnt: shapeUnary, OpClz: shapeUnary, OpCtz: shapeUnary, OpAndNot: shapeBinary,
	OpRegionEnter: {dst: opdReg, args: argsNone, mirOnly: true},
	OpRegionExit:  {a: opdReg, args: argsNone, mirOnly: true},
	OpFreeTop:     {a: opdReg, args: argsNone, mirOnly: true},
	OpAddChecked:  shapeBinary, OpSubChecked: shapeBinary, OpMulChecked: shapeBinary,
	OpDataAddr:     {dst: opdReg, args: argsNone, target: targetData},
	OpPrefetch:     {a: opdVal, b: opdVal, args: argsNone},
	OpMMIORead:     {dst: opdReg, a: opdVal, b: opdImm, args: argsNone},
	OpMMIOWrite:    {a: opdVal, b: opdImm, c: opdVal, args: argsNone},
	OpFuncAddr:     {dst: opdReg, args: argsNone, target: targetFunc},
	OpCallIndirect: {dst: opdReg | opdOpt, a: opdReg, args: argsAny, target: targetSig},
	OpFrameLoad:    {dst: opdReg, a: opdVal, b: opdImm, c: opdImm, args: argsNone},
	OpFrameStore:   {a: opdVal, b: opdImm, c: opdVal, d: opdImm, args: argsNone},
	OpFrameAddr:    {dst: opdReg, b: opdImm, args: argsNone},
	OpBlockLoad:    {dst: opdReg, a: opdVal, b: opdReg, c: opdImm, args: argsNone},
	OpBlockStore:   {a: opdVal, b: opdReg, c: opdVal, d: opdImm, args: argsNone},
}

// atomicArity is the argument count of each OpAtomic operation: the block,
// the index and the operands.
var atomicArity = map[string]int{atomicGet: 2, atomicSet: 3, atomicAdd: 3, atomicCAS: 4}

// checkInst validates the operand shape of inst: which fields hold values
// and of which kind, the argument count and the target. In lir mode stack
// slots may stand wherever a register may.
func checkInst(inst *Inst, lir bool) error {
	if int(inst.Op) >= len(opShapes) {
		return fmt.Errorf("unknown opcode %d", inst.Op)
	}
	s := opShapes[inst.Op]
	if lir && s.mirOnly {
		return fmt.Errorf("%s survives lowering", inst.Op)
	}
	field := func(name string, v Value, allow operand) error {
		if lir && allow&opdReg != 0 {
			allow |= opdSlot
		}
		ok := false
		switch v.Kind {
		case NoValue:
			ok = allow == opdNone || allow&opdOpt != 0
		case VReg:
			if v.ID < 0 {
				return fmt.Errorf("%s: negative register v%d in operand %s", inst.Op, v.ID, name)
			}
			ok = allow&opdReg != 0
		case Immediate:
			ok = allow&opdImm != 0
		case StackSlot:
			ok = allow&opdSlot != 0
		}
		if !ok {
			return fmt.Errorf("%s: operand %s may not be %s", inst.Op, name, v)
		}
		return nil
	}
	for _, f := range [...]struct {
		name  string
		v     Value
		allow operand
	}{{"dst", inst.Dst, s.dst}, {"a", inst.A, s.a}, {"b", inst.B, s.b}, {"c", inst.C, s.c}, {"d", inst.D, s.d}} {
		if err := field(f.name, f.v, f.allow); err != nil {
			return err
		}
	}
	if s.dst&opdReg != 0 && s.dst&opdOpt == 0 && inst.Dst.Kind == NoValue {
		return fmt.Errorf("%s: missing operand dst", inst.Op)
	}
	if inst.Cmp != CondNZ && !s.cmp {
		return fmt.Errorf("%s: unexpected condition %s", inst.Op, inst.Cmp)
	}
	if inst.Op == OpSelect && inst.Cmp == CondNZ && inst.B.Kind != NoValue {
		return fmt.Errorf("select.nz: operand b must be absent")
	}
	if inst.Op == OpSelect && inst.Cmp != CondNZ && inst.B.Kind == NoValue {
		return fmt.Errorf("select.%s: missing operand b", inst.Cmp)
	}
	if inst.Op != OpPhi && inst.Phi != nil {
		return fmt.Errorf("%s: phi arguments on a non-phi", inst.Op)
	}
	n := len(inst.Args)
	switch {
	case s.args == argsNone && n > 0, s.args >= 0 && n != s.args, s.args == argsAtLeast && n < 2:
		return fmt.Errorf("%s: %d arguments", inst.Op, n)
	}
	for i, v := range inst.Args {
		if err := field(fmt.Sprintf("arg%d", i), v, opdVal); err != nil {
			return err
		}
	}
	switch s.target {
	case targetNone:
		if inst.Target != "" {
			return fmt.Errorf("%s: unexpected target %q", inst.Op, inst.Target)
		}
	case targetFunc:
		if inst.Target == "" {
			return fmt.Errorf("%s: missing target", inst.Op)
		}
	case targetSys:
		if k, ok := sysArity[inst.Target]; !ok || k != n {
			return fmt.Errorf("system call %q with %d arguments", inst.Target, n)
		}
	case targetAtomic:
		if k, ok := atomicArity[inst.Target]; !ok || k != n {
			return fmt.Errorf("atomic %q with %d arguments", inst.Target, n)
		}
	case targetData:
		if inst.Target == "" {
			return fmt.Errorf("%s: missing constant symbol", inst.Op)
		}
	case targetVector:
		_, steps, _, err := decodeStridedProgram(inst.Target)
		if err != nil {
			return fmt.Errorf("vector: %v", err)
		}
		if k := vectorArgCount(steps); k != n {
			return fmt.Errorf("vector %q reads %d invariants, has %d", inst.Target, k, n)
		}
	case targetSig:
		sig, err := parseSig(inst.Target)
		if err != nil {
			return fmt.Errorf("%s: %v", inst.Op, err)
		}
		if len(sig.Params) != n {
			return fmt.Errorf("%s: %d arguments for signature %s", inst.Op, n, inst.Target)
		}
	case targetFence:
		if inst.Target != "" && inst.Target != fenceIO {
			return fmt.Errorf("fence: unknown kind %q", inst.Target)
		}
	}
	if (inst.Op == OpMMIORead || inst.Op == OpMMIOWrite) && !validMMIOWidth(inst.B.Imm) {
		return fmt.Errorf("%s: width %d", inst.Op, inst.B.Imm)
	}
	return nil
}

// checkTerm validates a terminator's shape.
// In lir mode stack slots may stand for registers.
func checkTerm(t *Term, lir bool) error {
	val := func(v Value) bool {
		return v.Kind == VReg && v.ID >= 0 || v.Kind == Immediate || lir && v.Kind == StackSlot
	}
	switch t.Kind {
	case TermReturn, TermExit:
		if !val(t.Value) {
			return fmt.Errorf("missing return value")
		}
	case TermBranch:
		if t.Then == "" || t.Else != "" {
			return fmt.Errorf("branch with targets %q, %q", t.Then, t.Else)
		}
	case TermIf:
		if !val(t.A) {
			return fmt.Errorf("conditional branch without operand a")
		}
		if (t.Cmp == CondNZ) != (t.B.Kind == NoValue) || t.B.Kind != NoValue && !val(t.B) {
			return fmt.Errorf("conditional branch %s with operand b %s", t.Cmp, t.B)
		}
	default:
		return fmt.Errorf("unknown terminator kind %d", t.Kind)
	}
	return nil
}
