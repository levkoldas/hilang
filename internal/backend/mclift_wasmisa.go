package backend

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"strconv"

	"hilang/internal/hash"
	"hilang/internal/vg"
)

// Wasm lifting (mclift.go's level 2 for the stack machine). The module is
// decoded independently of the encoder: its type, import, function,
// export, code and name sections. Each function body is lifted into
// allocated MIR over the encoder's local layout (newWasmFunctionEncoder:
// parameter i is local i, color c local params+c, spill slot s local
// slotBase+s/8): the operand stack is evaluated symbolically, every
// operation becomes the MIR instruction computing its value into a fresh
// temporary, and the structured control flow (block, loop, if/else, br,
// br_if, return) becomes a CFG of blocks. A comparison stays symbolic
// until a branch, select or i64.extend_i32_u consumes it; an i64.load,
// i64.store, load8_u or store8 address must be base + (index << 3) (or
// base + index for a byte), wrapped to 32 bits on wasm32, whose linear
// memory addresses are below 2^32. Runtime sequences with internal control
// flow and WASI calls (allocation, the argument vector, system calls,
// vector loops, atomics, spawn and join) are axioms, as on the native
// targets: a sequence lifts as the MIR instruction whose canonical
// encoding it equals byte for byte. Constant addresses are the data
// layout's (dataaddr_wasmisa.go), so a function is proved against its MIR
// with OpDataAddr resolved to those constants.

// wasmFuncType is a function type of the module's type section.
type wasmFuncType struct{ params, results []string }

// wasmModuleInfo is the part of a module the lifter reads.
type wasmModuleInfo struct {
	types    []wasmFuncType
	imports  []string // field name of each imported function, by index
	funcType []uint32 // type index of each defined function
	bodies   [][2]int // [start, end) of each defined function's body
	names    map[uint32]string
	start    uint32 // function index of the _start export
	hasStart bool
	// sharedMemory: memory 0 is the shared memory a wasi-threads module
	// imports as env.memory.
	sharedMemory bool
	// threadStart is the function index of the wasi_thread_start export.
	threadStart    uint32
	hasThreadStart bool
}

// wasmFail records the first decoding error of r.
func wasmFail(r *wasmReader, format string, args ...any) {
	if r.err == nil {
		r.err = fmt.Errorf(format, args...)
	}
}

// parseWasmModule decodes the sections the lifter needs.
func parseWasmModule(code []byte) (*wasmModuleInfo, error) {
	info := &wasmModuleInfo{names: map[uint32]string{}}
	r := &wasmReader{b: code, at: 8}
	for r.at < len(code) && r.err == nil {
		id := r.byte()
		size := r.uleb()
		if r.err != nil || size > uint64(len(code)-r.at) {
			return nil, fmt.Errorf("wasm: section %d overflows the module", id)
		}
		end := r.at + int(size)
		switch id {
		case 0:
			if r.name() != "name" {
				break
			}
			for r.at < end && r.err == nil {
				sub, subSize := r.byte(), r.uleb()
				subEnd := r.at + int(subSize)
				if sub == 1 {
					for n := r.uleb(); n > 0 && r.err == nil; n-- {
						index := uint32(r.uleb())
						info.names[index] = r.name()
					}
				}
				r.at = subEnd
			}
		case 1:
			for n := r.uleb(); n > 0 && r.err == nil; n-- {
				if r.byte() != 0x60 {
					wasmFail(r, "wasm: non-function type")
				}
				params := r.valTypes()
				info.types = append(info.types, wasmFuncType{params: params, results: r.valTypes()})
			}
		case 2:
			for n := r.uleb(); n > 0 && r.err == nil; n-- {
				module := r.name()
				field := r.name()
				switch kind := r.byte(); {
				case kind == 0:
					r.uleb()
					info.imports = append(info.imports, field)
				case kind == 2 && module == "env" && field == "memory" && !info.sharedMemory:
					if r.byte() != 0x03 {
						wasmFail(r, "wasm: the imported memory is not shared with a maximum")
					}
					r.uleb()
					r.uleb()
					info.sharedMemory = true
				default:
					wasmFail(r, "wasm: import %s.%s is neither a function nor the shared memory", module, field)
				}
			}
		case 3:
			for n := r.uleb(); n > 0 && r.err == nil; n-- {
				info.funcType = append(info.funcType, uint32(r.uleb()))
			}
		case 7:
			for n := r.uleb(); n > 0 && r.err == nil; n-- {
				name, kind, index := r.name(), r.byte(), uint32(r.uleb())
				if name == "_start" && kind == 0 {
					info.start, info.hasStart = index, true
				}
				if name == wasmThreadStart && kind == 0 {
					info.threadStart, info.hasThreadStart = index, true
				}
			}
		case 4:
			// funcref tables only (OpFuncAddr's slots,
			// indirect_wasmisa.go): call_indirect's own type check
			// needs nothing else of them.
			for n := r.uleb(); n > 0 && r.err == nil; n-- {
				if r.byte() != 0x70 {
					wasmFail(r, "wasm: a table of non-function references")
				}
				if r.byte() == 0x01 {
					r.uleb()
				}
				r.uleb()
			}
		case 10:
			for n := r.uleb(); n > 0 && r.err == nil; n-- {
				size := r.uleb()
				if r.err != nil || size > uint64(end-r.at) {
					wasmFail(r, "wasm: function body overflows the code section")
					break
				}
				info.bodies = append(info.bodies, [2]int{r.at, r.at + int(size)})
				r.at += int(size)
			}
		}
		if r.err == nil && r.at > end {
			wasmFail(r, "wasm: section %d overruns its size", id)
		}
		r.at = end
	}
	if r.err != nil {
		return nil, r.err
	}
	if len(info.bodies) != len(info.funcType) {
		return nil, fmt.Errorf("wasm: %d functions but %d bodies", len(info.funcType), len(info.bodies))
	}
	for _, t := range info.funcType {
		if int(t) >= len(info.types) {
			return nil, fmt.Errorf("wasm: function type %d out of range", t)
		}
	}
	return info, nil
}

// wasmSkipImmediates steps over the immediates of opcode op (and of the
// prefixed opcodes), which the structural check and dead code need.
func wasmSkipImmediates(r *wasmReader, op byte) {
	memarg := func() {
		if r.uleb()&0x40 != 0 {
			r.uleb() // memory index
		}
		r.uleb()
	}
	switch {
	case op == 0x02 || op == 0x03 || op == 0x04:
		r.byte() // the block type: void or one value type
	case op == 0x0c || op == 0x0d || op == 0x10 || op == 0x12 || op >= 0x20 && op <= 0x24:
		r.uleb()
	case op == 0x11 || op == 0x13: // call_indirect, return_call_indirect: type, table
		r.uleb()
		r.uleb()
	case op == 0x0e: // br_table
		for n := r.uleb() + 1; n > 0 && r.err == nil; n-- {
			r.uleb()
		}
	case op >= 0x28 && op <= 0x3e:
		memarg()
	case op == 0x3f || op == 0x40:
		r.uleb()
	case op == 0x41 || op == 0x42:
		r.sleb()
	case op == 0x43:
		r.at += 4
	case op == 0x44:
		r.at += 8
	case op == 0xfc:
		switch r.uleb() {
		case 0x08: // memory.init
			r.uleb()
			r.uleb()
		case 0x09, 0x0b: // data.drop, memory.fill
			r.uleb()
		case 0x0a: // memory.copy
			r.uleb()
			r.uleb()
		}
	case op == 0xfd:
		sub := r.uleb()
		switch {
		case sub <= 0x0b || sub >= 0x5c && sub <= 0x5f: // loads, stores
			memarg()
			if sub >= 0x54 && sub <= 0x5b {
				r.byte()
			}
		case sub >= 0x54 && sub <= 0x5b: // lane loads and stores
			memarg()
			r.byte()
		case sub == 0x0c || sub == 0x0d: // v128.const, i8x16.shuffle
			r.at += 16
		case sub >= 0x15 && sub <= 0x22: // lane extract and replace
			r.byte()
		}
	case op == 0xfe:
		if r.uleb() == 0x03 {
			r.byte() // atomic.fence's reserved byte
		} else {
			memarg()
		}
	}
	if r.at > len(r.b) {
		wasmFail(r, "truncated immediate")
	}
}

// wasmBodyStructure decodes a function body (its locals and code) with
// balanced structured control: every branch depth names an enclosing
// construct and the body's final end closes the function.
func wasmBodyStructure(body []byte) error {
	r := &wasmReader{b: body}
	for n := r.uleb(); n > 0 && r.err == nil; n-- {
		r.uleb()
		r.byte()
	}
	depth := 0
	for r.err == nil {
		if r.at >= len(body) {
			return fmt.Errorf("wasm: body has no final end")
		}
		op := r.byte()
		switch op {
		case 0x02, 0x03, 0x04:
			depth++
		case 0x0b:
			if depth == 0 {
				if r.at != len(body) {
					return fmt.Errorf("wasm: %d bytes after the body's end", len(body)-r.at)
				}
				return nil
			}
			depth--
		case 0x0c, 0x0d:
			at := r.at
			if d := r.uleb(); d > uint64(depth) {
				return fmt.Errorf("wasm: branch at %#x leaves the function (depth %d)", at, d)
			}
			continue
		}
		wasmSkipImmediates(r, op)
	}
	return r.err
}

// validateWasmModule validates the module structurally (Axiom A13, one
// wasm-validated record binding the module's bytes) and lifts each
// function body (relMachineValueGraph), recording relDecoded (the body
// decoded with balanced control) and the reason when it does not prove.
func validateWasmModule(m *Module, code []byte, rep *Report) error {
	if err := validateWasmBinary(code); err != nil {
		return err
	}
	byName := make(map[string]*Function, len(m.Functions))
	for i := range m.Functions {
		byName[m.Functions[i].Name] = &m.Functions[i]
	}
	module := PassValidation{Pass: stageEncode, Function: m.Entry, Before: byName[m.Entry].Hash(), After: hash.Bytes(code)}
	module.claim(relWasmValidated, code)
	rep.Validation = append(rep.Validation, module)
	info, err := parseWasmModule(code)
	if err != nil {
		return fmt.Errorf("backend: %w", err)
	}
	if !info.hasStart || info.names[info.start] != m.Entry {
		return fmt.Errorf("backend: wasm: _start is not the entry %s", m.Entry)
	}
	resolved, err := wasmResolveData(m, m.Functions)
	if err != nil {
		return err
	}
	memory64 := m.Target == WASM64
	imported := uint32(len(info.imports))
	threads, baseGlobal := wasmThreadGlobals(m)
	if info.sharedMemory != threads {
		return fmt.Errorf("backend: wasm: shared memory imported %t in a module with threads %t", info.sharedMemory, threads)
	}
	sys := wasmSysEnv{imports: map[string]uint32{}, heap: m.Heap, scratchBase: wasmRodataEnd(m), threads: threads, baseGlobal: baseGlobal}
	if threads {
		sys.spawnTargets = wasmSpawnTargets(resolved)
	}
	for i, field := range info.imports {
		for _, imp := range wasiImports {
			if imp.name == field {
				sys.imports[imp.kind] = uint32(i)
			}
		}
		if field == wasiThreadSpawnImport.name {
			sys.imports[wasiThreadSpawn] = uint32(i)
		}
	}
	indices := make(map[string]uint32, len(info.names))
	for index, name := range info.names {
		indices[name] = index
	}
	target := m.Target
	for i, span := range info.bodies {
		index := imported + uint32(i)
		name, ok := info.names[index]
		body := code[span[0]:span[1]]
		if threads && name == wasmThreadStart {
			if !info.hasThreadStart || info.threadStart != index {
				return fmt.Errorf("backend: wasm: %s is not the export %s", name, wasmThreadStart)
			}
			// The thread entry is the child's half of the spawn axiom:
			// the canonical code, byte for byte.
			want, err := wasmThreadStartBody(sys.spawnTargets, indices, baseGlobal)
			if err != nil {
				return err
			}
			if !bytes.Equal(body, want) {
				return fmt.Errorf("backend: wasm: %s differs from its canonical code", wasmThreadStart)
			}
			continue
		}
		fi := -1
		for j := range resolved {
			if resolved[j].Name == name {
				fi = j
			}
		}
		if !ok || fi < 0 {
			return fmt.Errorf("backend: wasm: function %d (%q) is not in the module's MIR", index, name)
		}
		fsys := sys
		if threads && name == m.Entry && m.rodata != nil {
			fsys.dataInit = len(m.rodata.bytes)
		}
		if err := wasmBodyStructure(body); err != nil {
			return fmt.Errorf("backend: %s: %w", name, err)
		}
		fn := byName[name]
		v := PassValidation{Pass: stageEncode, Function: name, Before: fn.Hash(), After: hash.Bytes(body)}
		g := &vg.Graph{}
		ra, rb, err := proveLifted(g, &resolved[fi], &wasmRegFile, target, func() (*Function, error) {
			return liftWasm(info, info.types[info.funcType[i]], body, &resolved[fi], memory64, indices, fsys)
		})
		if err == nil {
			v.claim(relMachineValueGraph, machineGraphPayload(g, ra, rb))
			rep.MachineProved = append(rep.MachineProved, name)
		} else {
			v.claim(relDecoded, []byte(string(target)+"\x00"+hex.EncodeToString(body)+"\x00"))
			rep.MachineDecoded = append(rep.MachineDecoded, MachineGap{Function: name, Reason: err.Error()})
		}
		rep.Validation = append(rep.Validation, v)
	}
	return nil
}

// wasmItemKind is what an operand stack entry holds.
type wasmItemKind uint8

const (
	wasmI64  wasmItemKind = iota // the i64 v
	wasmF64                      // the f64 whose bits v holds
	wasmCond                     // the i32 0/1 of c over a, b
	wasmBool                     // the i32 0/1 in v
	wasmWrap                     // the i32 low half of the i64 v
	wasmI32                      // the i32 constant k
)

type wasmItem struct {
	kind    wasmItemKind
	v, a, b Value
	c       Cond
	k       int64
}

// wasmLiftFrame is an enclosing block, loop or if. target is where a
// branch to it goes (a loop's header, else the code after its end);
// reached records a branch to end. dead frames open in dead code.
type wasmLiftFrame struct {
	kind         byte
	target, end  string
	elseLabel    string
	sawElse      bool
	reached      bool
	dead         bool
	enteredAlive bool
}

// wasmParamReg is the register parameter i of a lifted function reads
// (above every color: Wasm has 64).
const wasmParamReg = 256

// wasmRuntime is a runtime sequence's MIR instruction and its encoding.
type wasmRuntime struct {
	inst Inst
	code []byte
}

type wasmLifter struct {
	r          wasmReader
	info       *wasmModuleInfo
	memory64   bool
	params     int
	slotBase   int
	slotEnd    int
	localCount int
	runtime    []wasmRuntime
	temp       int
	defs       map[int]Inst // definitions of the temporaries
	stack      []wasmItem
	frames     []wasmLiftFrame
	blocks     []Block
	cur        int // the open block, -1 in dead code
	labels     int
	// indirect is the Target of the function's indirect calls of each
	// arity, "" where two differ (their declared rows): call_indirect
	// shows only the arity.
	indirect map[int]string
	// entry: the function is _start, which returns nothing; jumped holds
	// the blocks a return_call or return_call_indirect ends
	// (checkTailJumps).
	entry  bool
	jumped map[string]bool
}

// liftWasm lifts one function body. fn (its MIR, data addresses resolved)
// supplies the local layout and the runtime sequences' operands, whose
// encodings must match the body byte for byte.
func liftWasm(info *wasmModuleInfo, typ wasmFuncType, body []byte, fn *Function, memory64 bool, indices map[string]uint32, sys wasmSysEnv) (*Function, error) {
	entry := len(typ.params) == 0 && len(typ.results) == 0
	if !entry && (len(typ.results) != 1 || typ.results[0] != "i64") || len(typ.params) != len(fn.Params) {
		return nil, fmt.Errorf("type (%d params, %d results) does not match the function's signature", len(typ.params), len(typ.results))
	}
	for _, t := range typ.params {
		if t != "i64" {
			return nil, fmt.Errorf("parameter of type %s", t)
		}
	}
	enc := newWasmFunctionEncoder(fn, indices, memory64, sys)
	header := enc.body
	if sys.dataInit > 0 {
		// A wasi-threads entry first copies the constant pool to its
		// place: the module's initial memory the MIR assumes.
		header = append(bytes.Clone(header), wasmDataInit(sys.dataInit)...)
	}
	if !bytes.HasPrefix(body, header) {
		return nil, fmt.Errorf("local declarations differ from the layout of %s", fn.Name)
	}
	_, slots, _, _ := wasmLocalLayout(fn.Blocks)
	l := &wasmLifter{r: wasmReader{b: body, at: len(header)}, info: info, memory64: memory64, params: len(typ.params),
		slotBase: enc.slotBase, slotEnd: enc.slotBase + slots, temp: liftTemp0, defs: map[int]Inst{}, entry: entry}
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			switch inst.Op {
			case OpCallIndirect:
				if l.indirect == nil {
					l.indirect = map[int]string{}
				}
				n := len(inst.Args)
				if t, seen := l.indirect[n]; seen && t != inst.Target {
					l.indirect[n] = ""
				} else {
					l.indirect[n] = inst.Target
				}
				continue
			case OpAlloc, OpArgv, OpSys, OpVector, OpAtomic, OpSpawn, OpJoin:
			case OpHeapReset:
				if !sys.threads {
					continue
				}
			default:
				continue
			}
			enc.body = enc.body[:0]
			if err := enc.instr(inst); err != nil {
				return nil, fmt.Errorf("runtime sequence of %v: %w", inst.Op, err)
			}
			l.runtime = append(l.runtime, wasmRuntime{inst: inst, code: bytes.Clone(enc.body)})
		}
	}
	l.blocks = append(l.blocks, Block{Label: liftEntry})
	for i := range l.params {
		l.blocks[0].Insts = append(l.blocks[0].Insts, Inst{Op: OpLoadParam, Dst: regValue(wasmParamReg + i), B: immediate(uint64(i))})
	}
	first := l.label()
	l.blocks[0].Term = Term{Kind: TermBranch, Then: first}
	l.start(first)
	if err := l.run(); err != nil {
		return nil, fmt.Errorf("at %#x: %w", l.r.at, err)
	}
	lifted := &Function{Name: fn.Name, Params: fn.Params, Result: fn.Result, Facts: Facts{}, Blocks: l.reachable()}
	if !entry {
		if err := checkTailJumps(lifted, l.jumped); err != nil {
			return nil, err
		}
	}
	return lifted, nil
}

func (l *wasmLifter) label() string {
	l.labels++
	return "w" + strconv.Itoa(l.labels)
}

func (l *wasmLifter) start(label string) {
	l.blocks = append(l.blocks, Block{Label: label})
	l.cur = len(l.blocks) - 1
}

func (l *wasmLifter) emit(in Inst) {
	l.blocks[l.cur].Insts = append(l.blocks[l.cur].Insts, in)
}

// terminate ends the open block with t; the stack must be empty there.
func (l *wasmLifter) terminate(t Term) error {
	if len(l.stack) != 0 {
		return fmt.Errorf("%d values on the stack at a block boundary", len(l.stack))
	}
	l.blocks[l.cur].Term = t
	l.cur = -1
	return nil
}

// reachable keeps the blocks reachable from the entry.
func (l *wasmLifter) reachable() []Block {
	index := make(map[string]int, len(l.blocks))
	for i := range l.blocks {
		index[l.blocks[i].Label] = i
	}
	seen := make([]bool, len(l.blocks))
	stack := []int{0}
	seen[0] = true
	for len(stack) > 0 {
		b := &l.blocks[stack[len(stack)-1]]
		stack = stack[:len(stack)-1]
		for _, s := range [2]string{b.Term.Then, b.Term.Else} {
			if i, ok := index[s]; ok && s != "" && !seen[i] {
				seen[i] = true
				stack = append(stack, i)
			}
		}
	}
	out := l.blocks[:0]
	for i := range l.blocks {
		if seen[i] {
			out = append(out, l.blocks[i])
		}
	}
	return out
}

func (l *wasmLifter) newTemp() Value {
	l.temp++
	return regValue(l.temp)
}

// define emits in into a fresh temporary and returns it.
func (l *wasmLifter) define(in Inst) Value {
	t := l.newTemp()
	in.Dst = t
	l.emit(in)
	l.defs[t.ID] = in
	return t
}

// local maps local index n to its register, parameter register or spill
// slot; the encoder's scratch locals appear only inside runtime sequences.
func (l *wasmLifter) local(n uint64) (Value, error) {
	switch i := int(n); {
	case i < l.params:
		return regValue(wasmParamReg + i), nil
	case i < l.slotBase:
		return regValue(i - l.params), nil
	case i < l.slotEnd:
		return Value{Kind: StackSlot, ID: 8 * (i - l.slotBase)}, nil
	}
	return Value{}, fmt.Errorf("local %d outside the register and slot locals", n)
}

func (l *wasmLifter) push(it wasmItem) { l.stack = append(l.stack, it) }

func (l *wasmLifter) pop() (wasmItem, error) {
	if len(l.stack) == 0 {
		return wasmItem{}, fmt.Errorf("operand stack underflow")
	}
	it := l.stack[len(l.stack)-1]
	l.stack = l.stack[:len(l.stack)-1]
	return it, nil
}

func (l *wasmLifter) popKind(kind wasmItemKind) (Value, error) {
	it, err := l.pop()
	if err != nil {
		return Value{}, err
	}
	if it.kind != kind {
		return Value{}, fmt.Errorf("operand of kind %d where %d is expected", it.kind, kind)
	}
	return it.v, nil
}

// popI32 pops an i32 operand.
func (l *wasmLifter) popI32() (wasmItem, error) {
	it, err := l.pop()
	if err == nil && (it.kind == wasmI64 || it.kind == wasmF64) {
		err = fmt.Errorf("i64 or f64 operand where an i32 is expected")
	}
	return it, err
}

// low32 is the i64 zero extension of the wrapped value v.
func (l *wasmLifter) low32(v Value) Value {
	if v.Kind == Immediate {
		return immediate(v.Imm & 0xffffffff)
	}
	return l.define(Inst{Op: OpAnd, A: v, B: immediate(0xffffffff)})
}

// test is the condition an i32 operand is non-zero.
func (l *wasmLifter) test(it wasmItem) (Cond, Value, Value) {
	switch it.kind {
	case wasmCond:
		return it.c, it.a, it.b
	case wasmWrap:
		return CondNZ, l.low32(it.v), Value{}
	case wasmI32:
		return CondNZ, immediate(uint64(uint32(it.k))), Value{}
	}
	return CondNZ, it.v, Value{}
}

// widen is the i64 zero extension of an i32 operand.
func (l *wasmLifter) widen(it wasmItem) Value {
	switch it.kind {
	case wasmCond:
		op, b := OpSetNe, immediate(0)
		if it.c != CondNZ {
			op, _ = SetOf(it.c)
			b = it.b
		}
		return l.define(Inst{Op: op, A: it.a, B: b})
	case wasmWrap:
		return l.low32(it.v)
	case wasmI32:
		return immediate(uint64(uint32(it.k)))
	}
	return it.v
}

// materialize copies every stacked use of register r before r is written.
func (l *wasmLifter) materialize(r Value) {
	var copied Value
	fix := func(v *Value) {
		if *v == r {
			if copied.Kind == NoValue {
				copied = l.define(Inst{Op: OpMov, A: r})
			}
			*v = copied
		}
	}
	for i := range l.stack {
		fix(&l.stack[i].v)
		fix(&l.stack[i].a)
		fix(&l.stack[i].b)
	}
}

// address decodes a memory access's address: element (base +
// (index << 3)) or byte (base + index) addressing, wrapped on wasm32.
func (l *wasmLifter) address(element bool) (Value, Value, error) {
	it, err := l.pop()
	if err != nil {
		return Value{}, Value{}, err
	}
	if l.memory64 != (it.kind == wasmI64) || !l.memory64 && it.kind != wasmWrap {
		return Value{}, Value{}, fmt.Errorf("address operand of kind %d", it.kind)
	}
	sum, ok := l.defs[it.v.ID]
	if it.v.Kind != VReg || !ok || sum.Op != OpAdd {
		return Value{}, Value{}, fmt.Errorf("address is not a sum")
	}
	if !element {
		return sum.A, sum.B, nil
	}
	scaled := func(v Value) (Value, bool) {
		d, ok := l.defs[v.ID]
		if v.Kind != VReg || !ok || d.Op != OpShl || d.B != immediate(3) {
			return Value{}, false
		}
		return d.A, true
	}
	if index, ok := scaled(sum.B); ok {
		return sum.A, index, nil
	}
	if index, ok := scaled(sum.A); ok {
		return sum.B, index, nil
	}
	return Value{}, Value{}, fmt.Errorf("address is not base + 8·index")
}

// memarg reads a memory access's alignment and offset: memory 0 and no
// offset.
func (l *wasmLifter) memarg() error {
	align := l.r.uleb()
	if align&0x40 != 0 && l.r.uleb() != 0 {
		return fmt.Errorf("access to memory other than 0")
	}
	if off := l.r.uleb(); off != 0 {
		return fmt.Errorf("access with offset %d", off)
	}
	return l.r.err
}

// runtimeAt lifts the runtime sequence starting at the current position.
func (l *wasmLifter) runtimeAt() bool {
	rest := l.r.b[l.r.at:]
	for _, rt := range l.runtime {
		if bytes.HasPrefix(rest, rt.code) {
			l.emit(rt.inst)
			l.r.at += len(rt.code)
			return true
		}
	}
	return false
}

// run lifts the body's code up to its final end.
func (l *wasmLifter) run() error {
	for l.r.err == nil {
		if l.r.at >= len(l.r.b) {
			return fmt.Errorf("body has no final end")
		}
		if l.cur >= 0 && len(l.stack) == 0 && l.runtimeAt() {
			continue
		}
		op := l.r.byte()
		var done bool
		var err error
		if l.cur < 0 {
			done, err = l.dead(op)
		} else {
			done, err = l.live(op)
		}
		if err != nil {
			return err
		}
		if done {
			if l.r.at != len(l.r.b) {
				return fmt.Errorf("code after the body's end")
			}
			return nil
		}
	}
	return l.r.err
}

// dead steps over unreachable code, tracking the constructs it opens.
func (l *wasmLifter) dead(op byte) (bool, error) {
	switch op {
	case 0x02, 0x03, 0x04:
		l.r.byte()
		l.frames = append(l.frames, wasmLiftFrame{kind: op, dead: true})
		return false, nil
	case 0x05:
		if len(l.frames) == 0 {
			return false, fmt.Errorf("else outside an if")
		}
		f := &l.frames[len(l.frames)-1]
		if f.dead {
			return false, nil
		}
		f.sawElse = true
		l.start(f.elseLabel)
		return false, nil
	case 0x0b:
		if len(l.frames) == 0 {
			return true, nil
		}
		f := l.frames[len(l.frames)-1]
		l.frames = l.frames[:len(l.frames)-1]
		if f.dead {
			return false, nil
		}
		return false, l.close(f)
	}
	wasmSkipImmediates(&l.r, op)
	return false, l.r.err
}

// close ends frame f's construct, falling through to its end when the
// code before it is live.
func (l *wasmLifter) close(f wasmLiftFrame) error {
	if l.cur >= 0 {
		if err := l.terminate(Term{Kind: TermBranch, Then: f.end}); err != nil {
			return err
		}
		f.reached = true
	}
	if f.kind == 0x04 && !f.sawElse {
		// The missing else arm falls through to the end.
		l.blocks = append(l.blocks, Block{Label: f.elseLabel, Term: Term{Kind: TermBranch, Then: f.end}})
		f.reached = true
	}
	if f.reached {
		l.start(f.end)
	}
	return nil
}

// branchTerm is the conditional branch on i32 operand it.
func (l *wasmLifter) branchTerm(it wasmItem, then, els string) Term {
	c, a, b := l.test(it)
	return Term{Kind: TermIf, Cmp: c, A: a, B: b, Then: then, Else: els}
}

var wasmI64Binary = map[byte]Opcode{
	0x7c: OpAdd, 0x7d: OpSub, 0x7e: OpMul, 0x7f: OpDiv, 0x81: OpMod,
	0x83: OpAnd, 0x84: OpOr, 0x85: OpXor, 0x86: OpShl, 0x87: OpSar,
}

// wasmI64Compare maps the i64 comparisons to their predicates; unsigned
// reports the _u forms.
var wasmI64Compare = map[byte]struct {
	c        Cond
	unsigned bool
}{
	0x51: {CondEq, false}, 0x52: {CondNe, false}, 0x53: {CondLt, false}, 0x54: {CondLt, true},
	0x55: {CondGt, false}, 0x56: {CondGt, true}, 0x57: {CondLe, false}, 0x58: {CondLe, true},
	0x59: {CondGe, false}, 0x5a: {CondGe, true},
}

var wasmF64Binary = map[byte]Opcode{0xa0: OpFAdd, 0xa1: OpFSub, 0xa2: OpFMul, 0xa3: OpFDiv}

var wasmF64Compare = map[byte]Opcode{0x61: OpFEq, 0x62: OpFNe, 0x63: OpFLt, 0x65: OpFLe}

// live lifts one instruction of reachable code.
func (l *wasmLifter) live(op byte) (bool, error) {
	r := &l.r
	if mop, ok := wasmI64Binary[op]; ok {
		b, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		a, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: mop, A: a, B: b})})
		return false, nil
	}
	if cmp, ok := wasmI64Compare[op]; ok {
		b, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		a, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		if cmp.unsigned {
			// x <u y is (x ^ 2^63) <s (y ^ 2^63).
			flip := func(v Value) Value {
				if v.Kind == Immediate {
					return immediate(v.Imm ^ 1<<63)
				}
				return l.define(Inst{Op: OpXor, A: v, B: immediate(1 << 63)})
			}
			a, b = flip(a), flip(b)
		}
		l.push(wasmItem{kind: wasmCond, c: cmp.c, a: a, b: b})
		return false, nil
	}
	if fop, ok := wasmF64Binary[op]; ok {
		b, err := l.popKind(wasmF64)
		if err != nil {
			return false, err
		}
		a, err := l.popKind(wasmF64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmF64, v: l.define(Inst{Op: fop, A: a, B: b})})
		return false, nil
	}
	if fop, ok := wasmF64Compare[op]; ok {
		b, err := l.popKind(wasmF64)
		if err != nil {
			return false, err
		}
		a, err := l.popKind(wasmF64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmBool, v: l.define(Inst{Op: fop, A: a, B: b})})
		return false, nil
	}
	switch op {
	case 0x01: // nop
	case 0x02: // block
		if r.byte() != 0x40 {
			return false, fmt.Errorf("block with a result")
		}
		end := l.label()
		l.frames = append(l.frames, wasmLiftFrame{kind: op, target: end, end: end})
	case 0x03: // loop
		if r.byte() != 0x40 {
			return false, fmt.Errorf("loop with a result")
		}
		header := l.label()
		if err := l.terminate(Term{Kind: TermBranch, Then: header}); err != nil {
			return false, err
		}
		l.start(header)
		l.frames = append(l.frames, wasmLiftFrame{kind: op, target: header, end: l.label()})
	case 0x04: // if
		if r.byte() != 0x40 {
			return false, fmt.Errorf("if with a result")
		}
		it, err := l.popI32()
		if err != nil {
			return false, err
		}
		then, els, end := l.label(), l.label(), l.label()
		if err := l.terminate(l.branchTerm(it, then, els)); err != nil {
			return false, err
		}
		l.start(then)
		l.frames = append(l.frames, wasmLiftFrame{kind: op, target: end, end: end, elseLabel: els})
	case 0x05: // else
		if len(l.frames) == 0 || l.frames[len(l.frames)-1].kind != 0x04 {
			return false, fmt.Errorf("else outside an if")
		}
		f := &l.frames[len(l.frames)-1]
		if err := l.terminate(Term{Kind: TermBranch, Then: f.end}); err != nil {
			return false, err
		}
		f.reached, f.sawElse = true, true
		l.start(f.elseLabel)
	case 0x0b: // end
		if len(l.frames) == 0 {
			return true, fmt.Errorf("falls off the function's end")
		}
		f := l.frames[len(l.frames)-1]
		l.frames = l.frames[:len(l.frames)-1]
		return false, l.close(f)
	case 0x0c, 0x0d: // br, br_if
		var cond wasmItem
		if op == 0x0d {
			var err error
			if cond, err = l.popI32(); err != nil {
				return false, err
			}
		}
		d := r.uleb()
		if d >= uint64(len(l.frames)) {
			return false, fmt.Errorf("branch out of the function body")
		}
		f := &l.frames[len(l.frames)-1-int(d)]
		if f.kind != 0x03 {
			f.reached = true
		}
		if op == 0x0c {
			return false, l.terminate(Term{Kind: TermBranch, Then: f.target})
		}
		next := l.label()
		if err := l.terminate(l.branchTerm(cond, f.target, next)); err != nil {
			return false, err
		}
		l.start(next)
	case 0x0f: // return
		v, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		return false, l.terminate(Term{Kind: TermReturn, Value: v})
	case 0x10: // call
		return false, l.call(r.uleb())
	case 0x11: // call_indirect
		return false, l.callIndirect(r.uleb(), r.uleb())
	case 0x12, 0x13: // return_call, return_call_indirect
		if l.entry {
			return false, fmt.Errorf("tail call in _start")
		}
		var err error
		if op == 0x12 {
			if index := r.uleb(); index < uint64(len(l.info.imports)) {
				err = fmt.Errorf("return_call of the import %s", l.info.imports[index])
			} else {
				err = l.call(index)
			}
		} else {
			err = l.callIndirect(r.uleb(), r.uleb())
		}
		if err != nil {
			return false, err
		}
		v, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		if l.jumped == nil {
			l.jumped = map[string]bool{}
		}
		l.jumped[l.blocks[l.cur].Label] = true
		return false, l.terminate(Term{Kind: TermReturn, Value: v})
	case 0x1a: // drop
		_, err := l.pop()
		return false, err
	case 0x1b: // select
		it, err := l.popI32()
		if err != nil {
			return false, err
		}
		f, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		t, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		c, a, b := l.test(it)
		l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: OpSelect, Cmp: c, A: a, B: b, C: t, D: f})})
	case 0x20: // local.get
		v, err := l.local(r.uleb())
		if err != nil {
			return false, err
		}
		if v.Kind == StackSlot {
			v = l.define(Inst{Op: OpMov, A: v})
		}
		l.push(wasmItem{kind: wasmI64, v: v})
	case 0x21, 0x22: // local.set, local.tee
		dst, err := l.local(r.uleb())
		if err != nil {
			return false, err
		}
		v, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		if dst.Kind == VReg {
			l.materialize(dst)
		}
		l.emit(Inst{Op: OpMov, Dst: dst, A: v})
		if op == 0x22 {
			l.push(wasmItem{kind: wasmI64, v: v})
		}
	case 0x23: // global.get: the arena pointer, the profile counters
		switch r.uleb() {
		case 0:
			l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: OpHeapMark})})
		case 2:
			l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: OpProfileBase})})
		default:
			return false, fmt.Errorf("global.get outside a runtime sequence")
		}
	case 0x24: // global.set of the arena pointer
		if r.uleb() != 0 {
			return false, fmt.Errorf("global.set outside a runtime sequence")
		}
		v, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		l.emit(Inst{Op: OpHeapReset, A: v})
	case 0x29, 0x31: // i64.load, i64.load8_u
		if err := l.memarg(); err != nil {
			return false, err
		}
		base, index, err := l.address(op == 0x29)
		if err != nil {
			return false, err
		}
		mop := OpLoad
		if op == 0x31 {
			mop = OpLoadByte
		}
		l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: mop, A: base, B: index})})
	case 0x37, 0x3c: // i64.store, i64.store8
		if err := l.memarg(); err != nil {
			return false, err
		}
		v, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		base, index, err := l.address(op == 0x37)
		if err != nil {
			return false, err
		}
		mop := OpStore
		if op == 0x3c {
			mop = OpStoreByte
		}
		l.emit(Inst{Op: mop, A: base, B: index, C: v})
	case 0x41:
		l.push(wasmItem{kind: wasmI32, k: int64(int32(r.sleb()))})
	case 0x42:
		l.push(wasmItem{kind: wasmI64, v: immediate(uint64(r.sleb()))})
	case 0x45: // i32.eqz
		it, err := l.popI32()
		if err != nil {
			return false, err
		}
		c, a, b := l.test(it)
		if c == CondNZ {
			c, b = CondEq, immediate(0)
		} else {
			c, _ = c.Inverse()
		}
		l.push(wasmItem{kind: wasmCond, c: c, a: a, b: b})
	case 0x50: // i64.eqz
		a, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmCond, c: CondEq, a: a, b: immediate(0)})
	case 0x79, 0x7a, 0x7b: // i64.clz, ctz, popcnt
		a, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		mop := map[byte]Opcode{0x79: OpClz, 0x7a: OpCtz, 0x7b: OpPopcnt}[op]
		l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: mop, A: a})})
	case 0x88: // i64.shr_u by a constant: (x >>s k) & (2^64−1 >>u k)
		k, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		a, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		if k.Kind != Immediate {
			return false, fmt.Errorf("i64.shr_u by a variable count")
		}
		if n := k.Imm & 63; n != 0 {
			s := l.define(Inst{Op: OpSar, A: a, B: immediate(n)})
			a = l.define(Inst{Op: OpAnd, A: s, B: immediate(^uint64(0) >> n)})
		}
		l.push(wasmItem{kind: wasmI64, v: a})
	case 0x9f: // f64.sqrt
		a, err := l.popKind(wasmF64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmF64, v: l.define(Inst{Op: OpFSqrt, A: a})})
	case 0xa7: // i32.wrap_i64
		v, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmWrap, v: v})
	case 0xad: // i64.extend_i32_u
		it, err := l.popI32()
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmI64, v: l.widen(it)})
	case 0xb9: // f64.convert_i64_s
		a, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmF64, v: l.define(Inst{Op: OpIntToFloat, A: a})})
	case 0xbd: // i64.reinterpret_f64: the same bits
		v, err := l.popKind(wasmF64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmI64, v: v})
	case 0xbf: // f64.reinterpret_i64
		v, err := l.popKind(wasmI64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmF64, v: v})
	case 0xfc:
		if sub := r.uleb(); sub != 0x06 {
			return false, fmt.Errorf("unsupported 0xfc %#x", sub)
		}
		// i64.trunc_sat_f64_s: truncation saturating, NaN to 0, as
		// OpFloatToInt.
		a, err := l.popKind(wasmF64)
		if err != nil {
			return false, err
		}
		l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: OpFloatToInt, A: a})})
	case 0xfe:
		if sub := r.uleb(); sub != 0x03 || r.byte() != 0 {
			return false, fmt.Errorf("unsupported atomic %#x outside a runtime sequence", sub)
		}
		l.emit(Inst{Op: OpFence})
	default:
		return false, fmt.Errorf("unsupported opcode %#x", op)
	}
	return false, r.err
}

// call lifts a call: of proc_exit (then unreachable) as the exit, of a
// defined function as OpCall of its name.
func (l *wasmLifter) call(index uint64) error {
	if index < uint64(len(l.info.imports)) {
		if l.info.imports[index] != "proc_exit" {
			return fmt.Errorf("call of %s outside a runtime sequence", l.info.imports[index])
		}
		it, err := l.popI32()
		if err != nil {
			return err
		}
		status := it.v
		switch it.kind {
		case wasmI32:
			status = immediate(uint64(uint32(it.k)))
		case wasmWrap:
			// Only the status's low byte is observable.
		default:
			status = l.widen(it)
		}
		if l.r.byte() != 0x00 {
			return fmt.Errorf("proc_exit not followed by unreachable")
		}
		return l.terminate(Term{Kind: TermExit, Value: status})
	}
	fi := index - uint64(len(l.info.imports))
	if fi >= uint64(len(l.info.funcType)) {
		return fmt.Errorf("call of function %d out of range", index)
	}
	name, ok := l.info.names[uint32(index)]
	if !ok {
		return fmt.Errorf("call of unnamed function %d", index)
	}
	typ := l.info.types[l.info.funcType[fi]]
	if len(typ.results) != 1 || typ.results[0] != "i64" {
		return fmt.Errorf("call of %s without an i64 result", name)
	}
	args := make([]Value, len(typ.params))
	for i := len(args) - 1; i >= 0; i-- {
		v, err := l.popKind(wasmI64)
		if err != nil {
			return err
		}
		args[i] = v
	}
	l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: OpCall, Target: name, Args: args})})
	return nil
}

// callIndirect lifts call_indirect of type typ through table 0 as
// OpCallIndirect of the i64 code address the encoder wrapped to the
// table index (every slot is below 2^32).
func (l *wasmLifter) callIndirect(typ, table uint64) error {
	if table != 0 || typ >= uint64(len(l.info.types)) {
		return fmt.Errorf("call_indirect of type %d through table %d", typ, table)
	}
	t := l.info.types[typ]
	if len(t.results) != 1 || t.results[0] != "i64" {
		return fmt.Errorf("call_indirect without an i64 result")
	}
	target := l.indirect[len(t.params)]
	if target == "" {
		return fmt.Errorf("call_indirect of %d arguments matches no single indirect call of the function", len(t.params))
	}
	code, err := l.pop()
	if err != nil {
		return err
	}
	if code.kind != wasmWrap {
		return fmt.Errorf("call_indirect through an index that is not a wrapped code address")
	}
	args := make([]Value, len(t.params))
	for i := len(args) - 1; i >= 0; i-- {
		v, err := l.popKind(wasmI64)
		if err != nil {
			return err
		}
		args[i] = v
	}
	l.push(wasmItem{kind: wasmI64, v: l.define(Inst{Op: OpCallIndirect, A: code.v, Target: target, Args: args})})
	return nil
}
