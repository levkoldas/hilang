package shader

import (
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	"hilang/internal/core"
	"hilang/internal/domains/dfg"
)

// SPIR-V 1.3 (Khronos, "SPIR-V Specification", unified edition): a
// GLCompute shader over two storage buffers of 32-bit integers. Buffer 0
// (set 0, binding 0) holds the inputs, invocation g's parameter i at
// element g·P + i; buffer 1 (binding 1) receives invocation g's result at
// element g. Check proves every value fits the 32-bit lanes and no
// divisor is zero, so the code needs no trap checks.

const (
	spvMagic   = 0x07230203
	spvVersion = 0x00010300
	// LocalSize is the workgroup size of emitted kernels.
	LocalSize = 64
)

// Opcodes and enumerants used by the emitter.
const (
	opName                  = 5
	opExtension             = 10
	opMemoryModel           = 14
	opEntryPoint            = 15
	opExecutionMode         = 16
	opCapability            = 17
	opTypeVoid              = 19
	opTypeBool              = 20
	opTypeInt               = 21
	opTypeVector            = 23
	opTypeRuntimeArray      = 29
	opTypeStruct            = 30
	opTypePointer           = 32
	opTypeFunction          = 33
	opConstant              = 43
	opFunction              = 54
	opFunctionEnd           = 56
	opVariable              = 59
	opLoad                  = 61
	opStore                 = 62
	opAccessChain           = 65
	opDecorate              = 71
	opMemberDecorate        = 72
	opCompositeExtract      = 81
	opIAdd                  = 128
	opISub                  = 130
	opIMul                  = 132
	opSDiv                  = 135
	opSRem                  = 138
	opLogicalOr             = 166
	opLogicalAnd            = 167
	opSelect                = 169
	opIEqual                = 170
	opINotEqual             = 171
	opSGreaterThan          = 173
	opSGreaterThanEqual     = 175
	opSLessThan             = 177
	opSLessThanEqual        = 179
	opBitwiseOr             = 197
	opBitwiseXor            = 198
	opBitwiseAnd            = 199
	opLabel                 = 248
	opReturn                = 253
	capShader               = 1
	storageInput            = 1
	storageBuffer           = 12
	decorBlock              = 2
	decorArrayStride        = 6
	decorBuiltIn            = 11
	decorBinding            = 33
	decorDescriptorSet      = 34
	decorOffset             = 35
	builtinGlobalInvocation = 28
	modelGLCompute          = 5
	modeLocalSize           = 17
)

var intOps = map[string]uint32{
	"+": opIAdd, core.PrimAddWrap: opIAdd, "-": opISub, core.PrimSubWrap: opISub, "*": opIMul, core.PrimMulWrap: opIMul,
	"/": opSDiv, core.DivUnchecked: opSDiv, "%": opSRem, core.ModUnchecked: opSRem,
	"&": opBitwiseAnd, "|": opBitwiseOr, "^": opBitwiseXor,
}

var compareOps = map[string]uint32{
	"=": opIEqual, "==": opIEqual, "≡": opIEqual, "≠": opINotEqual, "!=": opINotEqual,
	"<": opSLessThan, "≤": opSLessThanEqual, "<=": opSLessThanEqual, ">": opSGreaterThan, "≥": opSGreaterThanEqual, ">=": opSGreaterThanEqual,
}

var logicOps = map[string]uint32{"&&": opLogicalAnd, "∧": opLogicalAnd, "||": opLogicalOr, "∨": opLogicalOr}

type assembler struct {
	words []uint32
	bound uint32
}

func (a *assembler) id() uint32 { a.bound++; return a.bound }

func (a *assembler) op(code uint32, operands ...uint32) {
	a.words = append(a.words, uint32(len(operands)+1)<<16|code)
	a.words = append(a.words, operands...)
}

func str(s string) []uint32 {
	b := append([]byte(s), 0)
	for len(b)%4 != 0 {
		b = append(b, 0)
	}
	out := make([]uint32, len(b)/4)
	for i := range out {
		out[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return out
}

// SPIRV emits the kernel as a SPIR-V module (Check must hold).
func (k Kernel) SPIRV() ([]byte, error) {
	if _, err := k.Check(); err != nil {
		return nil, err
	}
	g := k.Graph
	a := &assembler{}
	main, gid := a.id(), a.id()
	tVoid, tBool, tInt, tUint, tV3 := a.id(), a.id(), a.id(), a.id(), a.id()
	tFn, tArr, tStruct, tPtrSB, tPtrInt, tPtrIn := a.id(), a.id(), a.id(), a.id(), a.id(), a.id()
	in, out := a.id(), a.id()

	a.op(opCapability, capShader)
	a.op(opExtension, str("SPV_KHR_storage_buffer_storage_class")...)
	a.op(opMemoryModel, 0, 1) // Logical, GLSL450
	a.op(opEntryPoint, append(append([]uint32{modelGLCompute, main}, str("main")...), gid)...)
	a.op(opExecutionMode, main, modeLocalSize, LocalSize, 1, 1)
	a.op(opName, append([]uint32{main}, str(k.Decl)...)...)
	a.op(opDecorate, gid, decorBuiltIn, builtinGlobalInvocation)
	a.op(opDecorate, tArr, decorArrayStride, 4)
	a.op(opMemberDecorate, tStruct, 0, decorOffset, 0)
	a.op(opDecorate, tStruct, decorBlock)
	a.op(opDecorate, in, decorDescriptorSet, 0)
	a.op(opDecorate, in, decorBinding, 0)
	a.op(opDecorate, out, decorDescriptorSet, 0)
	a.op(opDecorate, out, decorBinding, 1)
	a.op(opTypeVoid, tVoid)
	a.op(opTypeBool, tBool)
	a.op(opTypeInt, tInt, 32, 1)
	a.op(opTypeInt, tUint, 32, 0)
	a.op(opTypeVector, tV3, tUint, 3)
	a.op(opTypeFunction, tFn, tVoid)
	a.op(opTypeRuntimeArray, tArr, tInt)
	a.op(opTypeStruct, tStruct, tArr)
	a.op(opTypePointer, tPtrSB, storageBuffer, tStruct)
	a.op(opTypePointer, tPtrInt, storageBuffer, tInt)
	a.op(opTypePointer, tPtrIn, storageInput, tV3)
	// Constants: member 0, the parameter count and offsets, the graph's.
	consts := map[int64]uint32{}
	constant := func(v int64) uint32 {
		if id, ok := consts[v]; ok {
			return id
		}
		id := a.id()
		consts[v] = id
		a.op(opConstant, tInt, id, uint32(int32(v)))
		return id
	}
	uconsts := map[uint32]uint32{}
	uconst := func(v uint32) uint32 {
		if id, ok := uconsts[v]; ok {
			return id
		}
		id := a.id()
		uconsts[v] = id
		a.op(opConstant, tUint, id, v)
		return id
	}
	zero, one := constant(0), constant(1)
	uconst(0)
	for i := range g.Params {
		uconst(uint32(i))
	}
	uconst(uint32(len(g.Params)))
	for _, n := range g.Nodes {
		if n.Kind == dfg.Const {
			constant(n.Value)
		}
	}
	a.op(opVariable, tPtrIn, gid, storageInput)
	a.op(opVariable, tPtrSB, in, storageBuffer)
	a.op(opVariable, tPtrSB, out, storageBuffer)

	a.op(opFunction, tVoid, main, 0, tFn)
	a.op(opLabel, a.id())
	v3 := a.id()
	a.op(opLoad, tV3, v3, gid)
	x := a.id()
	a.op(opCompositeExtract, tUint, x, v3, 0)
	base := a.id()
	a.op(opIMul, tUint, base, x, uconst(uint32(len(g.Params))))
	vals := make([]uint32, len(g.Nodes))
	for i, p := range g.Params {
		idx, ptr, v := a.id(), a.id(), a.id()
		a.op(opIAdd, tUint, idx, base, uconst(uint32(i)))
		a.op(opAccessChain, tPtrInt, ptr, in, uconst(0), idx)
		a.op(opLoad, tInt, v, ptr)
		vals[p] = v
	}
	asBool := func(v uint32) uint32 {
		b := a.id()
		a.op(opINotEqual, tBool, b, v, zero)
		return b
	}
	for i, n := range g.Nodes {
		switch n.Kind {
		case dfg.Param:
		case dfg.Const:
			vals[i] = constant(n.Value)
		case dfg.Select:
			r := a.id()
			a.op(opSelect, tInt, r, asBool(vals[n.Args[0]]), vals[n.Args[1]], vals[n.Args[2]])
			vals[i] = r
		case dfg.Prim:
			l, r := vals[n.Args[0]], vals[n.Args[1]]
			res := a.id()
			switch {
			case intOps[n.Op] != 0:
				a.op(intOps[n.Op], tInt, res, l, r)
			case compareOps[n.Op] != 0:
				b := a.id()
				a.op(compareOps[n.Op], tBool, b, l, r)
				a.op(opSelect, tInt, res, b, one, zero)
			case logicOps[n.Op] != 0:
				b := a.id()
				a.op(logicOps[n.Op], tBool, b, asBool(l), asBool(r))
				a.op(opSelect, tInt, res, b, one, zero)
			default:
				return nil, fmt.Errorf("spirv: %s: no instruction for %s", k.Decl, n.Op)
			}
			vals[i] = res
		default:
			return nil, fmt.Errorf("spirv: %s: no instruction for a %s node", k.Decl, n.Kind)
		}
	}
	ptr := a.id()
	a.op(opAccessChain, tPtrInt, ptr, out, uconst(0), x)
	a.op(opStore, ptr, vals[g.Result])
	a.op(opReturn)
	a.op(opFunctionEnd)

	words := append([]uint32{spvMagic, spvVersion, 0, a.bound + 1, 0}, a.words...)
	buf := make([]byte, 4*len(words))
	for i, w := range words {
		binary.LittleEndian.PutUint32(buf[4*i:], w)
	}
	return buf, nil
}

// Validate checks a module the emitter produced: with spirv-val (the
// Khronos validator, for the Vulkan 1.1 environment that SPIR-V 1.3
// targets) when it is installed, and always structurally — header, word
// counts, every result id defined once below the bound and before its
// uses in the function.
func Validate(module []byte) error {
	if err := structural(module); err != nil {
		return err
	}
	tool, err := exec.LookPath("spirv-val")
	if err != nil {
		return nil
	}
	dir, err := os.MkdirTemp("", "hilang-spirv")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "kernel.spv")
	if err := os.WriteFile(path, module, 0o600); err != nil {
		return err
	}
	if out, err := exec.Command(tool, "--target-env", "vulkan1.1", path).CombinedOutput(); err != nil {
		return fmt.Errorf("spirv-val: %v: %s", err, out)
	}
	return nil
}

type instr struct {
	op    uint32
	words []uint32 // operands
}

func decode(module []byte) ([]instr, uint32, error) {
	if len(module)%4 != 0 || len(module) < 20 {
		return nil, 0, fmt.Errorf("spirv: %d bytes is not a module", len(module))
	}
	w := make([]uint32, len(module)/4)
	for i := range w {
		w[i] = binary.LittleEndian.Uint32(module[4*i:])
	}
	if w[0] != spvMagic || w[1] != spvVersion || w[4] != 0 {
		return nil, 0, fmt.Errorf("spirv: bad header %#x %#x", w[0], w[1])
	}
	var out []instr
	for i := 5; i < len(w); {
		n := int(w[i] >> 16)
		if n == 0 || i+n > len(w) {
			return nil, 0, fmt.Errorf("spirv: bad word count at word %d", i)
		}
		out = append(out, instr{op: w[i] & 0xffff, words: w[i+1 : i+n]})
		i += n
	}
	return out, w[3], nil
}

// resultPos is the operand position of an instruction's result id (-1:
// none), for the opcodes the emitter uses.
func resultPos(op uint32) int {
	switch op {
	case opTypeVoid, opTypeBool, opTypeInt, opTypeVector, opTypeRuntimeArray, opTypeStruct, opTypePointer, opTypeFunction, opLabel:
		return 0
	case opConstant, opVariable, opFunction, opLoad, opAccessChain, opCompositeExtract, opSelect, opLogicalAnd, opLogicalOr,
		opIAdd, opISub, opIMul, opSDiv, opSRem, opBitwiseAnd, opBitwiseOr, opBitwiseXor,
		opIEqual, opINotEqual, opSLessThan, opSLessThanEqual, opSGreaterThan, opSGreaterThanEqual:
		return 1
	}
	return -1
}

func structural(module []byte) error {
	ins, bound, err := decode(module)
	if err != nil {
		return err
	}
	defined := map[uint32]bool{}
	for _, in := range ins {
		p := resultPos(in.op)
		if p < 0 {
			continue
		}
		if p >= len(in.words) {
			return fmt.Errorf("spirv: opcode %d lacks its result", in.op)
		}
		id := in.words[p]
		if id == 0 || id >= bound || defined[id] {
			return fmt.Errorf("spirv: result id %d is out of bounds or defined twice", id)
		}
		defined[id] = true
	}
	// In the function, every id operand of an arithmetic instruction is
	// defined before it.
	seen := map[uint32]bool{}
	inFunction := false
	for _, in := range ins {
		if in.op == opFunction {
			inFunction = true
		}
		p := resultPos(in.op)
		if inFunction && p == 1 && in.op != opFunction {
			for _, x := range in.words[2:] {
				if in.op == opCompositeExtract && x == in.words[len(in.words)-1] {
					continue // the literal index
				}
				if !seen[x] {
					return fmt.Errorf("spirv: id %d used before its definition", x)
				}
			}
		}
		if p >= 0 {
			seen[in.words[p]] = true
		}
	}
	return nil
}

// Run interprets an emitted module for invocation gid over the input
// buffer and returns the value it stores, implementing the instructions
// the emitter uses with SPIR-V's 32-bit semantics.
func Run(module []byte, input []int32, gid uint32) (int32, error) {
	ins, _, err := decode(module)
	if err != nil {
		return 0, err
	}
	val := map[uint32]int64{} // ints and bools (0/1); pointers: buffer indices
	consts := map[uint32]int64{}
	var inBuf, outBuf, gidVar uint32
	var out int32
	stored := false
	for _, in := range ins {
		w := in.words
		switch in.op {
		case opConstant:
			consts[w[1]] = int64(int32(w[2]))
			val[w[1]] = consts[w[1]]
		case opVariable:
			switch w[2] {
			case storageInput:
				gidVar = w[1]
			case storageBuffer:
				if inBuf == 0 {
					inBuf = w[1]
				} else {
					outBuf = w[1]
				}
			}
		case opLoad:
			if w[2] == gidVar {
				val[w[1]] = int64(gid)
				continue
			}
			i := val[w[2]]
			if i < 0 || i >= int64(len(input)) {
				return 0, fmt.Errorf("spirv: input index %d out of bounds", i)
			}
			val[w[1]] = int64(input[i])
		case opCompositeExtract:
			val[w[1]] = val[w[2]]
		case opAccessChain:
			if w[2] == inBuf {
				val[w[1]] = val[w[4]]
			} else if w[2] == outBuf {
				val[w[1]] = -1 - val[w[4]]
			}
		case opStore:
			out, stored = int32(val[w[1]]), true
		case opIAdd:
			val[w[1]] = int64(int32(val[w[2]] + val[w[3]]))
		case opISub:
			val[w[1]] = int64(int32(val[w[2]] - val[w[3]]))
		case opIMul:
			val[w[1]] = int64(int32(val[w[2]] * val[w[3]]))
		case opSDiv, opSRem:
			d := val[w[3]]
			if d == 0 {
				return 0, fmt.Errorf("spirv: division by zero is undefined")
			}
			if in.op == opSDiv {
				val[w[1]] = int64(int32(val[w[2]] / d))
			} else {
				val[w[1]] = int64(int32(val[w[2]] % d))
			}
		case opBitwiseAnd:
			val[w[1]] = int64(int32(val[w[2]] & val[w[3]]))
		case opBitwiseOr:
			val[w[1]] = int64(int32(val[w[2]] | val[w[3]]))
		case opBitwiseXor:
			val[w[1]] = int64(int32(val[w[2]] ^ val[w[3]]))
		case opIEqual, opINotEqual, opSLessThan, opSLessThanEqual, opSGreaterThan, opSGreaterThanEqual:
			x, y := val[w[2]], val[w[3]]
			r := map[uint32]bool{opIEqual: x == y, opINotEqual: x != y, opSLessThan: x < y, opSLessThanEqual: x <= y, opSGreaterThan: x > y, opSGreaterThanEqual: x >= y}[in.op]
			val[w[1]] = b2i(r)
		case opLogicalAnd:
			val[w[1]] = b2i(val[w[2]] != 0 && val[w[3]] != 0)
		case opLogicalOr:
			val[w[1]] = b2i(val[w[2]] != 0 || val[w[3]] != 0)
		case opSelect:
			if val[w[2]] != 0 {
				val[w[1]] = val[w[3]]
			} else {
				val[w[1]] = val[w[4]]
			}
		}
	}
	if !stored {
		return 0, fmt.Errorf("spirv: the kernel stores no result")
	}
	return out, nil
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}
