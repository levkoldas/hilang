package backend

import (
	"fmt"
	"slices"
	"strconv"
	"sync"

	"hilang/internal/hash"
)

var opNames = [...]string{
	OpMov: "mov", OpAdd: "add", OpSub: "sub", OpMul: "mul", OpMulHi: "mulhi", OpUMulHi: "umulhi",
	OpDiv: "div", OpMod: "mod", OpAnd: "and", OpOr: "or", OpXor: "xor",
	OpShl: "shl", OpSar: "sar", OpSetEq: "seteq", OpSetNe: "setne",
	OpSetLt: "setlt", OpSetLe: "setle", OpSetGt: "setgt", OpSetGe: "setge", OpSelect: "select",
	OpCall: "call", OpArgv: "argv", OpLoadParam: "param", OpPhi: "phi",
	OpAlloc: "alloc", OpLoad: "load", OpStore: "store", OpHeapMark: "heapmark", OpHeapReset: "heapreset",
	OpStoreByte: "storeb", OpLoadByte: "loadb", OpSys: "sys", OpProfileBase: "profbase", OpAtomic: "atomic", OpSpawn: "spawn", OpJoin: "join", OpFence: "fence", OpVector: "vector",
	OpFAdd: "fadd", OpFSub: "fsub", OpFMul: "fmul", OpFDiv: "fdiv", OpFSqrt: "fsqrt",
	OpFEq: "feq", OpFNe: "fne", OpFLt: "flt", OpFLe: "fle", OpIntToFloat: "itof", OpFloatToInt: "ftoi",
	OpPopcnt: "popcnt", OpClz: "clz", OpCtz: "ctz", OpAndNot: "andn",
	OpRegionEnter: "region.enter", OpRegionExit: "region.exit", OpFreeTop: "freetop",
	OpAddChecked: "addck", OpSubChecked: "subck", OpMulChecked: "mulck",
	OpDataAddr: "dataaddr", OpPrefetch: "prefetch",
	OpMMIORead: "mmio.read", OpMMIOWrite: "mmio.write", OpFuncAddr: "funcaddr", OpCallIndirect: "calli",
	OpFrameLoad: "frameload", OpFrameStore: "framestore", OpFrameAddr: "frameaddr",
	OpBlockLoad: "blockload", OpBlockStore: "blockstore",
}

func (op Opcode) String() string {
	if int(op) < len(opNames) && opNames[op] != "" {
		return opNames[op]
	}
	return fmt.Sprintf("op%d", uint8(op))
}

var condNames = [...]string{CondNZ: "nz", CondEq: "eq", CondNe: "ne", CondLt: "lt", CondLe: "le", CondGt: "gt", CondGe: "ge", CondTestZ: "tz", CondTestNZ: "tnz"}

func (c Cond) String() string {
	if int(c) < len(condNames) {
		return condNames[c]
	}
	return fmt.Sprintf("cond%d", uint8(c))
}

func (v Value) String() string {
	var buf [32]byte
	return string(v.appendText(buf[:0]))
}

func (v Value) appendText(dst []byte) []byte {
	switch v.Kind {
	case VReg:
		return strconv.AppendInt(append(dst, 'v'), int64(v.ID), 10)
	case Immediate:
		return strconv.AppendInt(append(dst, '#'), int64(v.Imm), 10)
	case StackSlot:
		return append(strconv.AppendInt(append(dst, "[sp+"...), int64(v.ID), 10), ']')
	}
	return append(dst, '_')
}

// String renders fn in its canonical, lossless text form; ParseFunction
// inverts it exactly. The unexported lowering statistics are not part of
// the text. Grammar, one item per line:
//
//	func "<name>" (<class>, ..) -> <class>[ cabi locs=[..] stack=<n> results=[..] retbuf=<n> vec=<n>]   (class: int | float)
//	facts pure=<b> open=<b> effects=[..] slots={..} const=<n|_> cold=[..] secret=[..] flowsecret=[..] noalloc=<b> size=<n>
//	block "<label>"[ cold][ hot]:
//	  <op>[.<cond>] <dst> <a> <b> <c> <d>[ @"<target>"][ (<v> ..)][ ["<pred>": <v>, ..]]
//	  ret <v> | exit <v> | br "<then>" | if.<cond> <a> <b> "<then>" "<else>"
func (fn *Function) String() string {
	buf := fn.borrowText()
	text := string(*buf)
	releaseMIRText(buf)
	return text
}

func (fn *Function) appendText(dst []byte) []byte {
	return fn.appendBody(fn.appendHeader(dst))
}

func (fn *Function) appendHeader(dst []byte) []byte {
	dst = strconv.AppendQuote(append(dst, "func "...), fn.Name)
	dst = append(dst, " ("...)
	for i, c := range fn.Params {
		if i > 0 {
			dst = append(dst, ", "...)
		}
		dst = append(dst, classNames[c]...)
	}
	dst = append(append(dst, ") -> "...), classNames[fn.Result]...)
	if c := fn.C; c != nil {
		dst = appendIntList(append(dst, " cabi locs=["...), c.Locs)
		dst = strconv.AppendInt(append(dst, " stack="...), int64(c.Stack), 10)
		dst = appendIntList(append(dst, " results=["...), c.Results)
		dst = strconv.AppendInt(append(dst, " retbuf="...), int64(c.RetBuf), 10)
		dst = strconv.AppendInt(append(dst, " vec="...), int64(c.VectorArgs), 10)
	}
	f := &fn.Facts
	dst = strconv.AppendBool(append(dst, "\nfacts pure="...), f.Pure)
	dst = strconv.AppendBool(append(dst, " open="...), f.OpenRow)
	dst = append(dst, " effects=["...)
	for i, e := range f.Effects {
		if i > 0 {
			dst = append(dst, ',')
		}
		dst = strconv.AppendQuote(dst, e)
	}
	dst = append(dst, "] slots={"...)
	var inline [8]string
	keys := slices.Grow(inline[:0], len(f.EvidenceSlots))
	for k := range f.EvidenceSlots {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for i, k := range keys {
		if i > 0 {
			dst = append(dst, ',')
		}
		dst = strconv.AppendQuote(dst, k)
		dst = strconv.AppendInt(append(dst, ':'), int64(f.EvidenceSlots[k]), 10)
	}
	dst = append(dst, "} const="...)
	if f.Constant == nil {
		dst = append(dst, '_')
	} else {
		dst = strconv.AppendUint(dst, *f.Constant, 10)
	}
	dst = appendIntList(append(dst, " cold=["...), f.ColdPaths)
	dst = appendIntList(append(dst, " secret=["...), f.Secret)
	dst = appendIntList(append(dst, " flowsecret=["...), f.FlowSecret)
	dst = strconv.AppendBool(append(dst, " noalloc="...), f.NoAlloc)
	return append(strconv.AppendInt(append(dst, " size="...), int64(f.SizeBudget), 10), '\n')
}

func (fn *Function) appendBody(dst []byte) []byte {
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		dst = strconv.AppendQuote(append(dst, "block "...), b.Label)
		if b.Cold {
			dst = append(dst, " cold"...)
		}
		if b.Hot {
			dst = append(dst, " hot"...)
		}
		dst = append(dst, ":\n"...)
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			dst = append(append(dst, ' ', ' '), inst.Op.String()...)
			if inst.Cmp != CondNZ {
				dst = append(append(dst, '.'), inst.Cmp.String()...)
			}
			dst = inst.Dst.appendText(append(dst, ' '))
			dst = inst.A.appendText(append(dst, ' '))
			dst = inst.B.appendText(append(dst, ' '))
			dst = inst.C.appendText(append(dst, ' '))
			dst = inst.D.appendText(append(dst, ' '))
			if inst.Target != "" {
				dst = strconv.AppendQuote(append(dst, " @"...), inst.Target)
			}
			if len(inst.Args) > 0 {
				dst = append(dst, " ("...)
				for i, v := range inst.Args {
					if i > 0 {
						dst = append(dst, ' ')
					}
					dst = v.appendText(dst)
				}
				dst = append(dst, ')')
			}
			if inst.Phi != nil {
				dst = append(dst, " ["...)
				for i, arg := range inst.Phi {
					if i > 0 {
						dst = append(dst, ", "...)
					}
					dst = strconv.AppendQuote(dst, arg.Pred)
					dst = arg.Value.appendText(append(dst, ": "...))
				}
				dst = append(dst, ']')
			}
			dst = append(dst, '\n')
		}
		t := &b.Term
		switch t.Kind {
		case TermReturn:
			dst = t.Value.appendText(append(dst, "  ret "...))
		case TermExit:
			dst = t.Value.appendText(append(dst, "  exit "...))
		case TermBranch:
			dst = strconv.AppendQuote(append(dst, "  br "...), t.Then)
		case TermIf:
			dst = append(append(dst, "  if."...), t.Cmp.String()...)
			dst = t.A.appendText(append(dst, ' '))
			dst = t.B.appendText(append(dst, ' '))
			dst = strconv.AppendQuote(append(dst, ' '), t.Then)
			dst = strconv.AppendQuote(append(dst, ' '), t.Else)
		default:
			dst = strconv.AppendUint(append(dst, "  term"...), uint64(t.Kind), 10)
		}
		dst = append(dst, '\n')
	}
	return dst
}

func appendIntList(dst []byte, xs []int) []byte {
	for i, x := range xs {
		if i > 0 {
			dst = append(dst, ',')
		}
		dst = strconv.AppendInt(dst, int64(x), 10)
	}
	return append(dst, ']')
}

var mirTextScratch = sync.Pool{New: func() any { return new([]byte) }}

// borrowText reuses storage for canonical text. Callers must consume or
// copy its bytes before releasing it.
func (fn *Function) borrowText() *[]byte {
	buf := mirTextScratch.Get().(*[]byte)
	*buf = fn.appendText((*buf)[:0])
	return buf
}

func releaseMIRText(buf *[]byte) {
	if cap(*buf) > 64<<10 {
		*buf = nil
	}
	mirTextScratch.Put(buf)
}

// Hash is the content address of fn's canonical text.
func (fn *Function) Hash() hash.Hash {
	buf := fn.borrowText()
	digest := hash.Bytes(*buf)
	releaseMIRText(buf)
	return digest
}
