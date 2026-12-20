package backend

import (
	"fmt"

	"hilang/internal/core"
)

// The platform C calling conventions (choices.md C21): System V x86-64,
// AAPCS64 (Linux: variadic arguments pass like fixed ones) and RISC-V
// LP64D. A C call is an OpCall whose callee's Signature carries a CConv:
// its IR arguments are machine words, each C argument one or more of them,
// and CConv places every word in a register or an outgoing stack word.
// Build marshals HILANG values into those words and the result back
// (builder.lowerCCall); the encoders add what the IR does not express:
// the vector-register count of a variadic x86-64 call (AL), the stores of
// a struct returned in registers into its buffer, and the hand-over of the
// arena to C code that may call back into HILANG (the thread's arena record).
//
// Scalars are 64-bit words: an intN_t or uintN_t is its value sign- or
// zero-extended (RISC-V also sign-extends a uint32_t argument from bit
// 31, as LP64 requires), a _Bool 0 or 1, a double its bit pattern, a
// pointer an address. A result narrower than 64 bits is extended by the
// caller (the callee leaves the upper bits unspecified). Structures follow
// the C layout of their scalar fields (each at its natural alignment):
//
//   - x86-64: one larger than 16 bytes (MEMORY) passes on the stack as its
//     eightbytes and returns through a hidden pointer in RDI; otherwise
//     each eightbyte is SSE when it holds only doubles, else INTEGER, and
//     the struct passes in registers when enough of both classes remain,
//     on the stack otherwise; it returns in RAX/RDX and XMM0/XMM1.
//   - AAPCS64: a homogeneous aggregate of one to four doubles (HFA) passes
//     in consecutive v registers (or on the stack, consuming them all);
//     another struct of at most 16 bytes in consecutive x registers (or on
//     the stack, consuming them all); a larger one by reference to a copy.
//     Results: an HFA in v0–v3, at most 16 bytes in x0/x1, larger ones
//     through a hidden pointer in x8.
//   - RISC-V: a struct of one double, two doubles, or a double and an
//     integer passes field by field in fa and a registers when enough
//     remain (the hardware floating-point convention), else as its words
//     in a registers, the second word on the stack when only one register
//     is left; a struct larger than 16 bytes by reference. A double in the
//     variadic part, or beyond fa7, passes in an integer register.
//     Results like arguments, larger ones through a hidden pointer in a0.

// cArgKind is how a C argument becomes IR words.
type cArgKind uint8

const (
	// cArgScalar: one word, the scalar (cArgWord).
	cArgScalar cArgKind = iota
	// cArgWords: a struct by value as the words of its C layout.
	cArgWords
	// cArgFields: a struct by value field by field, each word one field's
	// scalar (an AAPCS64 HFA, the RISC-V floating-point convention).
	cArgFields
	// cArgRef: a struct by reference, the address of a copy of its layout.
	cArgRef
	// cArgClosure: a callback with an environment, its code address and
	// the environment (two integer words).
	cArgClosure
)

// cResultKind is how a C result comes back.
type cResultKind uint8

const (
	cResultVoid cResultKind = iota
	cResultScalar
	// cResultRegs: a struct in registers, which the call stores into the
	// buffer CConv.RetBuf addresses, one register per layout word.
	cResultRegs
	// cResultMemory: a struct the callee writes through the hidden
	// pointer, IR word cCall.sret.
	cResultMemory
)

// cArg is the plan of one C argument: its kind and its first IR word.
type cArg struct {
	kind  cArgKind
	first int
}

// cCall is the lowering plan of a call by the C ABI, or of a function C
// code calls (a callback: scalars only).
type cCall struct {
	target Target
	decl   *core.ForeignDecl
	sig    Signature
	args   []cArg
	result cResultKind
	// sret is the IR word of the hidden result pointer, −1 without one.
	sret int
}

// cScalarBytes is the size, and alignment, of a C scalar.
func cScalarBytes(t core.ForeignType) int {
	switch t.Kind {
	case core.ForeignInt:
		return t.Bits / 8
	case core.ForeignBool:
		return 1
	}
	return 8
}

// cField is a struct field at its byte offset.
type cField struct {
	t   core.ForeignType
	off int
}

// cStructLayout lays a C struct out: each field at the next multiple of
// its size, the whole padded to its largest field.
func cStructLayout(t core.ForeignType) (fields []cField, size int) {
	align := 1
	for _, f := range t.Fields {
		n := cScalarBytes(f)
		size = (size + n - 1) / n * n
		fields = append(fields, cField{f, size})
		size += n
		align = max(align, n)
	}
	return fields, (size + align - 1) / align * align
}

// cStructWords is the number of 64-bit words a struct's layout covers.
func cStructWords(t core.ForeignType) int {
	_, size := cStructLayout(t)
	return (size + 7) / 8
}

// cWordFloat reports whether word w of t's layout holds only doubles
// (the x86-64 SSE class).
func cWordFloat(t core.ForeignType, w int) bool {
	fields, _ := cStructLayout(t)
	any := false
	for _, f := range fields {
		if f.off/8 != w {
			continue
		}
		if f.t.Kind != core.ForeignDouble {
			return false
		}
		any = true
	}
	return any
}

// cHFA reports whether t is an AAPCS64 homogeneous floating-point
// aggregate: one to four doubles.
func cHFA(t core.ForeignType) bool {
	if len(t.Fields) == 0 || len(t.Fields) > 4 {
		return false
	}
	for _, f := range t.Fields {
		if f.Kind != core.ForeignDouble {
			return false
		}
	}
	return true
}

// cRiscvFP reports whether t passes by the RISC-V hardware floating-point
// convention, and how many fa and a registers it then needs: one double,
// two doubles, or a double and an integer.
func cRiscvFP(t core.ForeignType) (fps, ints int, ok bool) {
	if len(t.Fields) == 0 || len(t.Fields) > 2 {
		return 0, 0, false
	}
	for _, f := range t.Fields {
		if f.Kind == core.ForeignDouble {
			fps++
		} else {
			ints++
		}
	}
	return fps, ints, fps > 0
}

// cPlacer assigns IR words to argument registers and stack words.
type cPlacer struct {
	ints, fps []int
	ni, nf    int
	stack     int
	locs      []int
	classes   []Class
}

func (p *cPlacer) add(loc int, c Class) {
	p.locs = append(p.locs, loc)
	p.classes = append(p.classes, c)
}

func (p *cPlacer) stackWord(c Class) {
	p.add(-1-p.stack, c)
	p.stack++
}

// intWord places a word in the next integer register, else the stack.
func (p *cPlacer) intWord() {
	if p.ni < len(p.ints) {
		p.add(p.ints[p.ni], ClassInt)
		p.ni++
		return
	}
	p.stackWord(ClassInt)
}

// fpWord places a double in the next floating-point register, else the
// stack.
func (p *cPlacer) fpWord() {
	if p.nf < len(p.fps) {
		p.add(p.fps[p.nf], ClassFloat)
		p.nf++
		return
	}
	p.stackWord(ClassFloat)
}

// cABI is one target's C calling convention.
type cABI struct {
	ints, fps       []int // argument registers
	intRet, fpRet   []int // result registers
	sret            int   // the hidden result pointer's register; −1: the first integer argument
	variadicVectors bool  // AL counts the vector registers of a variadic call
}

func cABIOf(target Target) (*cABI, error) {
	switch target {
	case X86_64, "":
		return &cABI{ints: x86RegFile.argColor, fps: x86RegFile.fpArgColor,
			intRet: []int{x86RAX, x86RDX}, fpRet: []int{x86XMM0, x86XMM0 + 1}, sret: -1, variadicVectors: true}, nil
	case AArch64:
		return &cABI{ints: armRegFile.argColor, fps: armRegFile.fpArgColor,
			intRet: []int{armX0, armX1}, fpRet: colorRange(armV0, armV0+3), sret: armX8}, nil
	case RISCV64:
		return &cABI{ints: riscvRegFile.argColor, fps: riscvRegFile.fpArgColor,
			intRet: []int{riscvA0, riscvA0 + 1}, fpRet: []int{riscvF0 + 10, riscvF0 + 11}, sret: -1}, nil
	}
	return nil, limitf(CapForeign, "backend: %s has no C calling convention: foreign functions need x86-64, AArch64 or RISC-V", target)
}

// planCCall classifies the C signature fd for target.
func planCCall(target Target, fd *core.ForeignDecl) (*cCall, error) {
	abi, err := cABIOf(target)
	if err != nil {
		return nil, err
	}
	c := &cCall{target: target, decl: fd, sret: -1}
	p := &cPlacer{ints: abi.ints, fps: abi.fps}
	conv := &CConv{RetBuf: -1, VectorArgs: -1}
	sig := Signature{C: conv}

	// The result decides the hidden pointer first: it takes the first
	// integer argument register (x86-64, RISC-V) or x8 (AArch64).
	res := fd.Result
	switch res.Kind {
	case core.ForeignVoid:
		c.result = cResultVoid
	case core.ForeignStruct:
		results, ok := cStructResult(target, abi, res)
		if !ok {
			c.result, c.sret = cResultMemory, 0
			if abi.sret >= 0 {
				p.add(abi.sret, ClassInt)
			} else {
				p.intWord()
			}
			break
		}
		c.result, conv.Results = cResultRegs, results
	case core.ForeignDouble:
		c.result, conv.Results = cResultScalar, []int{abi.fpRet[0]}
	case core.ForeignClosure:
		return nil, fmt.Errorf("backend: a C result is not a callback")
	default:
		c.result, conv.Results = cResultScalar, []int{abi.intRet[0]}
	}

	for i, t := range fd.Params {
		variadic := fd.Variadic >= 0 && i >= fd.Variadic
		arg := cArg{kind: cArgScalar, first: len(p.locs)}
		switch t.Kind {
		case core.ForeignDouble:
			if target == RISCV64 && (variadic || p.nf >= len(p.fps)) {
				p.intWord()
			} else {
				p.fpWord()
			}
		case core.ForeignClosure:
			arg.kind = cArgClosure
			p.intWord()
			p.intWord()
		case core.ForeignStruct:
			arg.kind = placeCStruct(target, p, t)
		default:
			p.intWord()
		}
		c.args = append(c.args, arg)
	}
	if c.result == cResultRegs {
		// The buffer's address waits in a stack word past the C
		// arguments, which the callee never touches.
		conv.RetBuf = len(p.locs)
		p.stackWord(ClassInt)
	}
	if fd.Variadic >= 0 && abi.variadicVectors {
		conv.VectorArgs = p.nf
	}
	conv.Locs, conv.Stack = p.locs, p.stack
	sig.Params = p.classes
	if len(conv.Results) > 0 && isFPColor(target, conv.Results[0]) {
		sig.Result = ClassFloat
	}
	c.sig = sig
	return c, nil
}

// isFPColor reports whether color is a floating-point register of target.
func isFPColor(target Target, color int) bool {
	switch target {
	case X86_64, "":
		return color >= x86XMM0
	case AArch64:
		return color >= armV0
	case RISCV64:
		return color >= riscvF0
	}
	return false
}

// cStructResult is the registers a struct result comes back in, one per
// layout word (false: through a hidden pointer).
func cStructResult(target Target, abi *cABI, t core.ForeignType) ([]int, bool) {
	words := cStructWords(t)
	switch target {
	case AArch64:
		if cHFA(t) {
			return abi.fpRet[:len(t.Fields)], true
		}
		if words > 2 {
			return nil, false
		}
		return abi.intRet[:words], true
	case RISCV64:
		if words > 2 {
			return nil, false
		}
		if _, _, ok := cRiscvFP(t); ok {
			var regs []int
			ni, nf := 0, 0
			for _, f := range t.Fields {
				if f.Kind == core.ForeignDouble {
					regs = append(regs, abi.fpRet[nf])
					nf++
				} else {
					regs = append(regs, abi.intRet[ni])
					ni++
				}
			}
			return regs, true
		}
		return abi.intRet[:words], true
	}
	if words > 2 {
		return nil, false
	}
	var regs []int
	ni, nf := 0, 0
	for w := range words {
		if cWordFloat(t, w) {
			regs = append(regs, abi.fpRet[nf])
			nf++
		} else {
			regs = append(regs, abi.intRet[ni])
			ni++
		}
	}
	return regs, true
}

// placeCStruct places a struct argument's words.
func placeCStruct(target Target, p *cPlacer, t core.ForeignType) cArgKind {
	words := cStructWords(t)
	switch target {
	case AArch64:
		if cHFA(t) {
			if p.nf+len(t.Fields) <= len(p.fps) {
				for range t.Fields {
					p.fpWord()
				}
			} else {
				p.nf = len(p.fps)
				for range t.Fields {
					p.stackWord(ClassFloat)
				}
			}
			return cArgFields
		}
		if words > 2 {
			p.intWord()
			return cArgRef
		}
		if p.ni+words <= len(p.ints) {
			for range words {
				p.intWord()
			}
		} else {
			p.ni = len(p.ints)
			for range words {
				p.stackWord(ClassInt)
			}
		}
		return cArgWords
	case RISCV64:
		if words > 2 {
			p.intWord()
			return cArgRef
		}
		if fps, ints, ok := cRiscvFP(t); ok && p.nf+fps <= len(p.fps) && p.ni+ints <= len(p.ints) {
			for _, f := range t.Fields {
				if f.Kind == core.ForeignDouble {
					p.fpWord()
				} else {
					p.intWord()
				}
			}
			return cArgFields
		}
		for range words {
			p.intWord()
		}
		return cArgWords
	}
	// x86-64.
	if words > 2 {
		for range words {
			p.stackWord(ClassInt)
		}
		return cArgWords
	}
	nInt, nFP := 0, 0
	for w := range words {
		if cWordFloat(t, w) {
			nFP++
		} else {
			nInt++
		}
	}
	if p.ni+nInt > len(p.ints) || p.nf+nFP > len(p.fps) {
		for range words {
			p.stackWord(ClassInt)
		}
		return cArgWords
	}
	for w := range words {
		if cWordFloat(t, w) {
			p.fpWord()
		} else {
			p.intWord()
		}
	}
	return cArgWords
}

// cArenaColors are the registers the arena record holds, word by word, on
// target: the arena pointer and limit of an allocating module, then the
// profile base of an instrumented one.
func cArenaColors(target Target, heap, profile bool) []int {
	if !heap {
		return nil
	}
	var regs []int
	switch target {
	case AArch64:
		regs = []int{armX28, armX27, armX26}
	case RISCV64:
		regs = []int{riscvS11, riscvS10, riscvS9}
	default:
		regs = []int{x86R15, x86R14, x86R13}
	}
	if !profile {
		regs = regs[:2]
	}
	return regs
}
