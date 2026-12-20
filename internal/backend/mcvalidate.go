package backend

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"golang.org/x/arch/arm64/arm64asm"
	"golang.org/x/arch/x86/x86asm"

	"hilang/internal/hash"
	"hilang/internal/vg"
)

// Machine-code translation validation, level 1: the encoders' output is
// decoded by an independent decoder (golang.org/x/arch, plus decodeBMI
// for the BMI instructions it lacks) and checked for structural
// integrity. Level 2 (mclift.go) lifts the decoded code into
// a value graph and proves it equal to the allocated MIR.

// machineInst is one decoded instruction: its byte offset and length,
// and for a direct branch or call its target offset.
type machineInst struct {
	at, size int
	x86      x86asm.Inst
	arm      armMachineInst
	rv       riscvMachineInst
	target   int  // branch or call target (byte offset), when hasTarget
	call     bool // the target is called (x86 CALL, AArch64 BL)
	jump     bool // an unconditional jump (x86 JMP, AArch64 B)
	hasTo    bool
	bmi      *bmiInst // a BMI instruction x86asm does not decode
	// bpf is an eBPF instruction's bytes (16 for lddw), a view of the
	// decoded code.
	bpf []byte
	// endbr is endbr64 (f3 0f 1e fa), which x86asm v0.28.0 does not
	// decode: an indirect-branch landing pad, a no-op otherwise (x86 is
	// NOP).
	endbr bool
	// builtin is a runtime sequence the x86 lifter collapsed into this
	// pseudo-instruction (mclift_runtime.go).
	builtin *builtinInst
}

// The lifter uses AArch64 encoding bits and the structural check uses the
// opcode. Keep the decoded operands only long enough to extract the target.
type armMachineInst struct {
	Enc uint32
	Op  arm64asm.Op
}

func (a armMachineInst) String() string {
	if a.Op == 0 {
		// The fallback decoder recognized an instruction arm64asm lacks.
		return (arm64asm.Inst{Enc: a.Enc}).String()
	}
	var word [4]byte
	binary.LittleEndian.PutUint32(word[:], a.Enc)
	inst, err := arm64asm.Decode(word[:])
	if err != nil {
		return fmt.Sprintf("%s (decode %#08x: %v)", a.Op, a.Enc, err)
	}
	return inst.String()
}

// bmiInst is a register-direct 64-bit BMI1/BMI2 instruction of VEX map
// 0F38 (Intel SDM vol. 2): andn dst, vvvv, rm (dst = ^vvvv & rm), shlx,
// sarx and shrx dst, rm, vvvv (dst = rm shifted by vvvv mod 64).
type bmiInst struct {
	op            string // "andn", "shlx", "sarx", "shrx"
	dst, rm, vvvv int
}

// armUndecoded recognizes the instructions the encoder emits that
// arm64asm v0.28.0 does not decode (Arm ARM C6.2): FEAT_CSSC 64-bit ctz
// and cnt (sf=1 101 1010 110 00000 00011 0/1 Rn Rd) and FEAT_LSE 64-bit
// casal (11 001000 111 Rs 1 11111 Rn Rt) and ldaddal (11 111000 111 Rs
// 0 000 00 Rn Rt).
func armUndecoded(w uint32) bool {
	return w&0xfffff800 == 0xdac01800 || w&0xffe0fc00 == 0xc8e0fc00 || w&0xffe0fc00 == 0xf8e00000
}

// decodeBMI decodes the VEX-encoded BMI instructions x86asm v0.28.0
// rejects ("unknown AVX Opcode"): c4 [R̄X̄B̄ 00010] [W=1 v̄vvv L=0 pp] op
// modrm with mod = 11.
func decodeBMI(b []byte) (*bmiInst, bool) {
	if len(b) < 5 || b[0] != 0xc4 || b[1]&0x1f != 2 || b[2]&0x84 != 0x80 || b[4]>>6 != 3 {
		return nil, false
	}
	pp := b[2] & 3
	var op string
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
		return nil, false
	}
	return &bmiInst{
		op:   op,
		dst:  int(^b[1]>>7&1)<<3 | int(b[4]>>3&7),
		rm:   int(^b[1]>>5&1)<<3 | int(b[4]&7),
		vvvv: int(^b[2] >> 3 & 15),
	}, true
}

// Cache only results of the independent decoder (or its existing ISA
// fallback), keyed by all 32 encoding bits. Offsets stay PC-relative.
type armDecodeEntry struct {
	inst              armMachineInst
	relative          int
	hasTo, call, jump bool
	valid             bool
}

const armDecodeCacheBits = 7

type armDecodeCache [1 << armDecodeCacheBits]armDecodeEntry

func (c *armDecodeCache) decode(w uint32, data []byte) (armDecodeEntry, error) {
	// Multiplicative indexing mixes the register and immediate bits into the index.
	slot := &c[(w*0x9e3779b1)>>(32-armDecodeCacheBits)]
	if slot.valid && slot.inst.Enc == w {
		return *slot, nil
	}
	inst, err := arm64asm.Decode(data)
	if err != nil {
		if !armUndecoded(w) {
			return armDecodeEntry{}, err
		}
		inst = arm64asm.Inst{Enc: w}
	}
	e := armDecodeEntry{inst: armMachineInst{Enc: w, Op: inst.Op}, call: inst.Op == arm64asm.BL, valid: true}
	for i := range inst.Args {
		if rel, ok := inst.Args[i].(arm64asm.PCRel); ok {
			e.relative, e.hasTo = int(rel), true
		}
	}
	if inst.Op == arm64asm.B {
		_, cond := inst.Args[0].(arm64asm.Cond)
		e.jump = !cond
	}
	*slot = e
	return e, nil
}

// machineDecoder owns the scratch for one translation-validation run.
// A subsequent decode may overwrite the returned instructions.
type machineDecoder struct {
	insts []machineInst
	arm   armDecodeCache
}

func (d *machineDecoder) decodeArm(code []byte, start, end int) ([]machineInst, error) {
	words := (end - start) / 4
	if cap(d.insts) < words {
		d.insts = make([]machineInst, words)
	} else {
		d.insts = d.insts[:words]
	}
	for i := range d.insts {
		at := start + 4*i
		word := code[at : at+4]
		w := binary.LittleEndian.Uint32(word)
		e, err := d.arm.decode(w, word)
		if err != nil {
			return nil, fmt.Errorf("undecodable word %#08x at %#x: %v", w, at, err)
		}
		mi := machineInst{at: at, size: 4, arm: e.inst, hasTo: e.hasTo, call: e.call, jump: e.jump}
		if e.hasTo {
			mi.target = at + e.relative
		}
		d.insts[i] = mi
	}
	if at := start + 4*words; at < end {
		return nil, fmt.Errorf("%d trailing bytes at %#x", end-at, at)
	}
	return d.insts, nil
}

func (d *machineDecoder) decode(target Target, code []byte, start, end int) ([]machineInst, error) {
	switch target {
	case AArch64:
		return d.decodeArm(code, start, end)
	case RISCV64:
		return d.decodeRiscv(code, start, end)
	case BPF:
		return d.decodeBPF(code, start, end)
	}
	out := d.insts[:0]
	for at := start; at < end; {
		mi := machineInst{at: at}
		if bmi, ok := decodeBMI(code[at:end]); ok {
			mi.bmi, mi.size = bmi, 5
			out = append(out, mi)
			at += mi.size
			continue
		}
		if bytes.HasPrefix(code[at:end], x86Endbr64) {
			mi.x86, mi.size, mi.endbr = x86asm.Inst{Op: x86asm.NOP, Len: 4}, 4, true
			out = append(out, mi)
			at += mi.size
			continue
		}
		inst, err := x86asm.Decode(code[at:end], 64)
		if err != nil {
			return nil, fmt.Errorf("undecodable bytes % x at %#x: %v", code[at:min(end, at+8)], at, err)
		}
		if inst.Op == x86asm.VZEROUPPER {
			// x86asm v0.28.0 decodes VZEROUPPER (VEX + 77, no ModRM)
			// one byte too long; its length is the VEX prefix's
			// (2 bytes for c5, 3 for c4) plus the opcode byte.
			inst.Len = 3
			if code[at] == 0xc4 {
				inst.Len = 4
			}
		}
		signExtendDisp32(&inst)
		mi.x86, mi.size = inst, inst.Len
		for _, a := range inst.Args {
			if rel, ok := a.(x86asm.Rel); ok {
				mi.target, mi.hasTo = at+inst.Len+int(rel), true
			}
		}
		mi.call = inst.Op == x86asm.CALL
		mi.jump = inst.Op == x86asm.JMP
		out = append(out, mi)
		at += mi.size
	}
	d.insts = out
	return out, nil
}

// checkMachineStructure decodes function fi's bytes with an independent
// decoder (x86asm in 64-bit mode, arm64asm): every byte of the function
// belongs to a decoded instruction, every block starts on an instruction
// boundary (so decoding from each block start reaches the next one
// exactly), every jump targets an instruction boundary of the function
// or a function start, and every call a function start. With a single
// map, targets outside the function are accepted (its callees' code is
// absent). Inter-function padding lies outside every [Start, End).
func checkMachineStructure(target Target, code []byte, maps []FuncMap, fi int) error {
	var d machineDecoder
	_, err := d.checked(target, code, maps[fi], indexMachineFunctions(maps), len(maps) == 1)
	return err
}

func indexMachineFunctions(maps []FuncMap) map[int]*FuncMap {
	starts := make(map[int]*FuncMap, len(maps))
	for i := range maps {
		starts[maps[i].Start] = &maps[i]
	}
	return starts
}

// checked validates structure before handing instructions to the lifter.
func (d *machineDecoder) checked(target Target, code []byte, fm FuncMap, starts map[int]*FuncMap, single bool) ([]machineInst, error) {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("backend: machine check %s: %s", fm.Name, fmt.Sprintf(format, args...))
	}
	if fm.Start < 0 || fm.End > len(code) || fm.Start > fm.End {
		return nil, fail("range [%d, %d) outside %d bytes", fm.Start, fm.End, len(code))
	}
	insts, err := d.decode(target, code, fm.Start, fm.End)
	if err != nil {
		return nil, fail("%v", err)
	}
	var inline [32]uint64
	var boundary bitset
	wordAligned := target == AArch64 || target == RISCV64
	if !wordAligned {
		span := fm.End - fm.Start
		if span <= 64*len(inline) {
			boundary = inline[:(span+63)/64]
		} else {
			boundary = newBitset(span)
		}
		for i := range insts {
			boundary.set(insts[i].at - fm.Start)
		}
	}
	atBoundary := func(at int) bool {
		offset := at - fm.Start
		if wordAligned {
			// Every full word was independently decoded above.
			return offset&3 == 0
		}
		return boundary.has(offset)
	}
	for i, b := range fm.BlockStarts {
		if b != fm.End && (b < fm.Start || b >= fm.End || !atBoundary(b)) {
			return nil, fail("block %d starts inside an instruction at %#x", i, b)
		}
	}
	external := func(t int) bool {
		return starts[t] != nil || single && (t < fm.Start || t >= fm.End)
	}
	for i := range insts {
		mi := &insts[i]
		if _, ok := externCall(target, fm, mi); ok && mi.hasTo {
			continue // resolved by the linker
		}
		switch {
		case !mi.hasTo:
		case mi.call:
			if !external(mi.target) {
				return nil, fail("call at %#x targets %#x, no function start", mi.at, mi.target)
			}
		case mi.target >= fm.Start && mi.target < fm.End:
			if !atBoundary(mi.target) {
				return nil, fail("branch at %#x targets %#x inside an instruction", mi.at, mi.target)
			}
		case !external(mi.target):
			if target == AArch64 && !isArmBranch(mi.arm.Op) {
				continue // a PC-relative address (adr, literal load), not a branch
			}
			return nil, fail("branch at %#x leaves the function to %#x", mi.at, mi.target)
		}
	}
	return insts, nil
}

func isArmBranch(op arm64asm.Op) bool {
	switch op {
	case arm64asm.B, arm64asm.BL, arm64asm.CBZ, arm64asm.CBNZ, arm64asm.TBZ, arm64asm.TBNZ:
		return true
	}
	return false
}

// relDecoded: a function's machine code checked by checkMachineStructure
// alone (level 1); the payload is the target, NUL, the hex of the
// function's bytes, NUL, and the function-relative offsets (decimal,
// comma-separated) of its calls into other objects, whose fields the
// linker fills. A Wasm function's bytes are its body, checked by
// wasmBodyStructure.
const relDecoded = "decoded"

// decodedPayload is fm's relDecoded payload.
func decodedPayload(target Target, code []byte, fm FuncMap) []byte {
	out := []byte(string(target) + "\x00" + hex.EncodeToString(code[fm.Start:fm.End]) + "\x00")
	offsets := make([]int, 0, len(fm.Calls))
	for at := range fm.Calls {
		offsets = append(offsets, at-fm.Start)
	}
	slices.Sort(offsets)
	for i, at := range offsets {
		if i > 0 {
			out = append(out, ',')
		}
		out = strconv.AppendInt(out, int64(at), 10)
	}
	return out
}

// checkDecodedPayload re-runs checkMachineStructure on a relDecoded claim
// as a single function at offset 0 and binds its code bytes to afterHash.
func checkDecodedPayload(_, afterHash hash.Hash, payload []byte) error {
	parts := strings.Split(string(payload), "\x00")
	if len(parts) != 3 {
		return fmt.Errorf("backend: decoded claim: want target, code and external calls")
	}
	tgt, hx := parts[0], parts[1]
	code, err := hex.DecodeString(hx)
	if err != nil {
		return fmt.Errorf("backend: decoded claim: %w", err)
	}
	if afterHash != (hash.Hash{}) && hash.Bytes(code) != afterHash {
		return fmt.Errorf("backend: decoded claim: machine code bytes do not match claim digest")
	}
	var calls map[int]ExternCall
	if parts[2] != "" {
		calls = map[int]ExternCall{}
		for _, f := range strings.Split(parts[2], ",") {
			at, err := strconv.Atoi(f)
			if err != nil || at < 0 || at >= len(code) {
				return fmt.Errorf("backend: decoded claim: bad external call offset %q", f)
			}
			calls[at] = ExternCall{}
		}
	}
	target := Target(tgt)
	switch target {
	case X86_64, AArch64, RISCV64, BPF:
	case WASM32, WASM64:
		if calls != nil {
			return fmt.Errorf("backend: decoded claim: Wasm calls need no fields")
		}
		return wasmBodyStructure(code)
	default:
		return fmt.Errorf("backend: decoded claim: unsupported target %q", tgt)
	}
	return checkMachineStructure(target, code, []FuncMap{{Name: "claim", End: len(code), BlockStarts: []int{0}, Calls: calls}}, 0)
}

// relWasmValidated certifies a compiled Wasm32/Wasm64 module's binary format,
// section ordering/bounds, matching function/code body counts, _start export,
// and absence of GC/reference types (Axiom A13).
const relWasmValidated = "wasm-validated"

// validateWasmBinary checks a Wasm binary module structurally and verifies
// Axiom A13 (no GC/struct/array/reference heap types).
func validateWasmBinary(code []byte) error {
	if len(code) < 8 {
		return fmt.Errorf("backend: wasm validation: truncated module (%d bytes)", len(code))
	}
	if string(code[:4]) != "\x00asm" || binary.LittleEndian.Uint32(code[4:8]) != 1 {
		return fmt.Errorf("backend: wasm validation: invalid magic or version")
	}
	pos := 8
	readU := func() (uint64, error) {
		v, n := binary.Uvarint(code[pos:])
		if n <= 0 {
			return 0, fmt.Errorf("backend: wasm validation: bad uleb128 at %#x", pos)
		}
		pos += n
		return v, nil
	}
	// sectionRank is each known section's place in a module: the data
	// count section (12) comes between the element and code sections.
	sectionRank := [13]byte{1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 12: 10, 10: 11, 11: 12}
	lastRank, lastSec := byte(0), byte(0)
	var funcCount, codeCount uint64
	hasStartExport := false
	for pos < len(code) {
		secID := code[pos]
		pos++
		size, err := readU()
		if err != nil {
			return err
		}
		if size > uint64(len(code)-pos) {
			return fmt.Errorf("backend: wasm validation: section %d overflows module", secID)
		}
		end := pos + int(size)
		if secID != 0 {
			if secID > 12 || sectionRank[secID] <= lastRank {
				return fmt.Errorf("backend: wasm validation: section %d out of order after %d", secID, lastSec)
			}
			lastRank, lastSec = sectionRank[secID], secID
		}
		switch secID {
		case 1: // type section: reject GC / struct / array composite types (0x5e, 0x5f, 0x4e, 0x50)
			cnt, err := readU()
			if err != nil {
				return err
			}
			for range cnt {
				if pos >= end {
					return fmt.Errorf("backend: wasm validation: truncated type section")
				}
				form := code[pos]
				if form != 0x60 {
					return fmt.Errorf("backend: wasm validation: non-func type form %#x violates Axiom A13 (no GC)", form)
				}
				pos++
				for range 2 {
					nTypes, err := readU()
					if err != nil {
						return err
					}
					for range nTypes {
						if pos >= end {
							return fmt.Errorf("backend: wasm validation: truncated type list")
						}
						vt := code[pos]
						pos++
						// Allow only scalar + SIMD128 value types (i32, i64, f32, f64, v128).
						switch vt {
						case 0x7f, 0x7e, 0x7d, 0x7c, 0x7b:
						default:
							return fmt.Errorf("backend: wasm validation: forbidden value/GC type %#x", vt)
						}
					}
				}
			}
		case 3: // function section
			if funcCount, err = readU(); err != nil {
				return err
			}
		case 4: // table section: MVP funcref tables only (indirect calls)
			cnt, err := readU()
			if err != nil {
				return err
			}
			for range cnt {
				if pos+2 > end || code[pos] != 0x70 {
					return fmt.Errorf("backend: wasm validation: table of a reference type other than funcref violates Axiom A13")
				}
				flags := code[pos+1]
				pos += 2
				for range 1 + int(flags&1) {
					if _, err := readU(); err != nil {
						return err
					}
				}
			}
		case 7: // export section
			cnt, err := readU()
			if err != nil {
				return err
			}
			for range cnt {
				nlen, err := readU()
				if err != nil || pos+int(nlen)+1 > end {
					return fmt.Errorf("backend: wasm validation: truncated export")
				}
				name := string(code[pos : pos+int(nlen)])
				pos += int(nlen)
				kind := code[pos]
				pos++
				if _, err := readU(); err != nil {
					return err
				}
				if name == "_start" && kind == 0 {
					hasStartExport = true
				}
			}
		case 10: // code section
			if codeCount, err = readU(); err != nil {
				return err
			}
			for range codeCount {
				bsz, err := readU()
				if err != nil || bsz == 0 || pos+int(bsz) > end {
					return fmt.Errorf("backend: wasm validation: invalid function body size")
				}
				if code[pos+int(bsz)-1] != 0x0b {
					return fmt.Errorf("backend: wasm validation: function body missing end opcode 0x0b")
				}
				pos += int(bsz)
			}
		}
		pos = end
	}
	if funcCount != codeCount {
		return fmt.Errorf("backend: wasm validation: %d functions vs %d code bodies", funcCount, codeCount)
	}
	if !hasStartExport && funcCount > 0 {
		return fmt.Errorf("backend: wasm validation: missing _start export")
	}
	return nil
}

func checkWasmValidatedPayload(_, afterHash hash.Hash, payload []byte) error {
	if afterHash != (hash.Hash{}) && hash.Bytes(payload) != afterHash {
		return fmt.Errorf("backend: wasm-validated claim: wasm bytes do not match claim digest")
	}
	return validateWasmBinary(payload)
}

// MachineGap is a function whose encoded code was only decoded and
// structure-checked (level 1), with the reason it is not machine-proved:
// the instruction the lifter does not cover, or the proof that failed.
type MachineGap struct {
	Function, Reason string
}

// validateMachine checks m's encoded code (maps from EncodeObject) per
// function: the structure always (an error is an encoder bug), then the
// semantics by lifting (relMachineValueGraph), recording relDecoded and
// the reason in Report.MachineDecoded when the lift or the proof does not
// succeed. Wasm modules are validated structurally as a whole (Axiom A13)
// and each function body is lifted from the stack machine (mclift_wasmisa.go).
func validateMachine(m *Module, code []byte, maps []FuncMap, rep *Report) error {
	if m.Target == WASM32 || m.Target == WASM64 {
		return validateWasmModule(m, code, rep)
	}
	rf := regFileOf(m)
	byName := make(map[string]*Function, len(m.Functions))
	for i := range m.Functions {
		byName[m.Functions[i].Name] = &m.Functions[i]
	}
	starts := indexMachineFunctions(maps)
	target := m.Target
	if target == "" {
		target = X86_64
	}
	var decoder machineDecoder
	for _, fm := range maps {
		insts, err := decoder.checked(target, code, fm, starts, len(maps) == 1)
		if err != nil {
			return err
		}
		fn := byName[fm.Name]
		fm.Vectors = vectorInsts(fn)
		v := PassValidation{Pass: stageEncode, Function: fm.Name, Before: fn.Hash(), After: hash.Bytes(code[fm.Start:fm.End])}
		g := &vg.Graph{}
		ra, rb, err := proveLifted(g, kernelReference(fn, target), rf, target, func() (*Function, error) {
			return liftFunction(target, insts, fm, starts, rf)
		})
		if err == nil {
			v.claim(relMachineValueGraph, machineGraphPayload(g, ra, rb))
			rep.MachineProved = append(rep.MachineProved, fm.Name)
		} else {
			v.claim(relDecoded, decodedPayload(target, code, fm))
			rep.MachineDecoded = append(rep.MachineDecoded, MachineGap{Function: fm.Name, Reason: err.Error()})
		}
		rep.Validation = append(rep.Validation, v)
	}
	return nil
}

// vectorInsts lists fn's OpVector instructions.
func vectorInsts(fn *Function) []Inst {
	var out []Inst
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			if inst.Op == OpVector {
				out = append(out, inst)
			}
		}
	}
	return out
}

// vectorPrograms lists the distinct programs of vectors.
func vectorPrograms(vectors []Inst) []string {
	var out []string
	for _, v := range vectors {
		if !slices.Contains(out, v.Target) {
			out = append(out, v.Target)
		}
	}
	return out
}

// proveLifted graphs fn (allocated MIR) and the function lift returns into
// g and proves them equal, or explains which step failed. On success g
// holds the subgraph the two roots ra and rb reach.
func proveLifted(g *vg.Graph, fn *Function, rf *regFile, target Target, lift func() (*Function, error)) (ra, rb int32, err error) {
	ra, ok := valueGraphAllocated(g, fn, rf, target)
	if !ok {
		return 0, 0, fmt.Errorf("allocated MIR has no value graph (irreducible or over %d nodes)", vgBudget)
	}
	lifted, err := lift()
	if err != nil {
		return 0, 0, fmt.Errorf("lift: %w", err)
	}
	if rb, ok = valueGraphAllocated(g, lifted, rf, target); !ok {
		return 0, 0, fmt.Errorf("lifted code has no value graph (irreducible or over %d nodes)", vgBudget)
	}
	// The proof needs only the values the two outcomes reach: the
	// lifted code also defines registers no instruction reads (the
	// addresses lea computes into scratch registers).
	reached, roots := g.Reachable(ra, rb)
	*g = *reached
	ra, rb = roots[0], roots[1]
	if !vg.Prove(g, ra, rb, vgBudget) {
		return 0, 0, fmt.Errorf("value graphs of the lifted code and the allocated MIR not proved equal")
	}
	return ra, rb, nil
}

// machineGraphPayload is a relMachineValueGraph claim's payload: the graph
// and the two roots it proves equal.
func machineGraphPayload(g *vg.Graph, ra, rb int32) []byte {
	payload := binary.AppendUvarint(g.Encode(), uint64(ra))
	return binary.AppendUvarint(payload, uint64(rb))
}

// validateCFProtect implements the §4.4 cf-protect pass: it verifies that
// emitted code has no indirect branch other than an OpCallIndirect's
// call or tail jump, and that CET landing pads (endbr64 on x86-64) appear at every
// indirect-branch target (exported and address-taken functions, the
// stack-overflow signal handler) if and only if the target CPU enables
// FeatureIBT (Axiom A14: zero landing-pad cost when disabled). An
// indirect call's targets are exactly the address-taken functions, so
// under IBT every one it may reach starts with endbr64.
func validateCFProtect(m *Module, code []byte, maps []FuncMap, rep *Report) error {
	byName := make(map[string]*Function, len(m.Functions))
	for i := range m.Functions {
		byName[m.Functions[i].Name] = &m.Functions[i]
	}
	target := m.Target
	if target == "" {
		target = X86_64
	}
	if target == X86_64 && len(maps) > 0 {
		env := m.env()
		ibt := m.CPU.Has(FeatureIBT)
		starts := indexMachineFunctions(maps)
		var decoder machineDecoder
		for _, fm := range maps {
			insts, err := decoder.checked(target, code, fm, starts, len(maps) == 1)
			if err != nil {
				return err
			}
			needPad := ibt && env.indirect[fm.Name]
			hasPad := len(insts) > 0 && insts[0].endbr
			if needPad && !hasPad {
				return fmt.Errorf("backend: cf-protect: indirect-branch target %s missing endbr64 under IBT", fm.Name)
			}
			if !needPad && hasPad {
				return fmt.Errorf("backend: cf-protect: unexpected endbr64 at start of %s", fm.Name)
			}
			for _, mi := range insts {
				if mi.endbr && !ibt {
					return fmt.Errorf("backend: cf-protect: %s emitted endbr64 without FeatureIBT", fm.Name)
				}
				if (mi.x86.Op == x86asm.CALL || mi.x86.Op == x86asm.JMP) && !mi.hasTo && fm.Indirect[mi.at] == "" {
					return fmt.Errorf("backend: cf-protect: %s has unguarded indirect branch %s at %#x", fm.Name, mi.x86.Op, mi.at)
				}
			}
		}
	}
	recordChecks(stageCFProtect, m, rep)
	return nil
}

// signExtendDisp32 fixes the memory operands of inst: x86asm v0.28.0
// zero-extends a disp32, and 64-bit addressing sign-extends it (Intel
// SDM vol. 2, 2.2.1.3), so [r - 1000000] is not [r + 0xfff0bdc0].
func signExtendDisp32(inst *x86asm.Inst) {
	if inst.AddrSize != 64 {
		return
	}
	for i, a := range inst.Args {
		if m, ok := a.(x86asm.Mem); ok {
			m.Disp = int64(int32(m.Disp))
			inst.Args[i] = m
		}
	}
}
