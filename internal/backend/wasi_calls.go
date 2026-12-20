package backend

// WASI calls made from a parameter list (the system calls of std::io's
// file, directory, environment and clock operations on Wasm). Each
// parameter is an OpSys operand passed as an i32 or i64 value, a
// constant, or the address of a buffer: an operand the call reads (a
// path) or writes (a stat record, a time, directory entries). The result
// is 0 on success and −errno on failure; what the call writes is read
// back from its buffers.
//
// On wasm32 the program's memory is WASI's and a buffer is passed in
// place. On wasm64 WASI sees only the window (memory 1): the buffers are
// laid out in it one after another from wasiScratch, each 8-aligned, the
// window grows to fit, the buffers the call reads are copied in before
// it and those it writes are copied back after it succeeds.

// wasiParam is one parameter of a WASI call.
type wasiParam struct {
	operand int    // the OpSys operand, or -1: the constant value
	value   uint64 // the constant
	i64     bool   // an i64 parameter (else i32)
	buffer  int    // wasiValue, or the buffer's direction
	length  int    // a buffer's byte length: operand length, or -1: size
	size    uint64
}

const (
	wasiValue = iota
	wasiIn    // the call reads the buffer
	wasiOut   // the call writes the buffer
)

// wasiPreopenParam is the first preopened directory, against which
// paths resolve; wasiFollow are the lookup flags that follow symbolic
// links.
var (
	wasiPreopenParam = wasiParam{operand: -1, value: wasiPreopen}
	wasiFollow       = wasiParam{operand: -1, value: 1}
)

func wasiOperand(i int) wasiParam { return wasiParam{operand: i} }

// wasiPath is a path parameter pair: the address of operand i, read for
// operand i+1 bytes, and that length.
func wasiPath(i int) []wasiParam {
	return []wasiParam{{operand: i, buffer: wasiIn, length: i + 1}, wasiOperand(i + 1)}
}

func wasiOutBuffer(i int, size uint64) wasiParam {
	return wasiParam{operand: i, buffer: wasiOut, length: -1, size: size}
}

func wasiParams(groups ...[]wasiParam) []wasiParam {
	var out []wasiParam
	for _, g := range groups {
		out = append(out, g...)
	}
	return out
}

// wasiCalls are the parameter lists of the system calls wasiCall makes.
var wasiCalls = map[string][]wasiParam{
	sysFilestat: wasiParams([]wasiParam{wasiPreopenParam, wasiFollow}, wasiPath(0), []wasiParam{wasiOutBuffer(2, wasiFilestatSize)}),
	sysUnlink:   wasiParams([]wasiParam{wasiPreopenParam}, wasiPath(0)),
	sysRmdir:    wasiParams([]wasiParam{wasiPreopenParam}, wasiPath(0)),
	sysMkdir:    wasiParams([]wasiParam{wasiPreopenParam}, wasiPath(0)),
	sysRename:   wasiParams([]wasiParam{wasiPreopenParam}, wasiPath(0), []wasiParam{wasiPreopenParam}, wasiPath(2)),
	sysReaddir: {wasiOperand(0), {operand: 1, buffer: wasiOut, length: 2}, wasiOperand(2),
		{operand: 3, i64: true}, wasiOutBuffer(4, 4)},
	sysClockTimeGet: {wasiOperand(0), {operand: -1, value: 1, i64: true}, wasiOutBuffer(1, 8)},
	sysPollOneoff: {{operand: 0, buffer: wasiIn, length: -1, size: wasiSubscriptionSize},
		wasiOutBuffer(1, wasiEventSize), {operand: -1, value: 1}, wasiOutBuffer(2, 4)},
	sysArgsSizesGet:    {wasiOutBuffer(0, 4), wasiOutBuffer(1, 4)},
	sysArgsGet:         {{operand: 0, buffer: wasiOut, length: 2}, {operand: 1, buffer: wasiOut, length: 3}},
	sysEnvironSizesGet: {wasiOutBuffer(0, 4), wasiOutBuffer(1, 4)},
	sysEnvironGet:      {{operand: 0, buffer: wasiOut, length: 2}, {operand: 1, buffer: wasiOut, length: 3}},
}

// wasiCallNames are the WASI functions of wasiCalls in import order
// (args_sizes_get and args_get are imported for OpArgv already).
var wasiCallNames = []string{sysFilestat, sysUnlink, sysRmdir, sysMkdir, sysRename, sysReaddir,
	sysClockTimeGet, sysPollOneoff, sysEnvironSizesGet, sysEnvironGet}

// wasiImportNames are the WASI names of the calls whose kind is not
// their name.
var wasiImportNames = map[string]string{
	sysUnlink: "path_unlink_file", sysRmdir: "path_remove_directory", sysMkdir: "path_create_directory",
	sysRename: "path_rename",
}

// wasiCallImports are the imports of wasiCallNames, their value types
// read off the parameter lists.
func wasiCallImports() []wasiImport {
	out := make([]wasiImport, 0, len(wasiCallNames))
	for _, kind := range wasiCallNames {
		name := kind
		if n, ok := wasiImportNames[kind]; ok {
			name = n
		}
		types := make([]byte, len(wasiCalls[kind]))
		for i, p := range wasiCalls[kind] {
			types[i] = 0x7f
			if p.i64 {
				types[i] = 0x7e
			}
		}
		out = append(out, wasiImport{kind, name, types})
	}
	return out
}

const (
	// path_open's oflags (creat, directory) and fdflags (append); the
	// rights a directory is opened with (fd_readdir).
	wasiCreate        = 0x1
	wasiDirectory     = 0x2
	wasiFdAppend      = 0x1
	wasiRightsReaddir = 0x4000
	// The sizes of a filestat, a subscription and an event.
	wasiFilestatSize     = 64
	wasiSubscriptionSize = 48
	wasiEventSize        = 32
	// wasiCallBuffers bounds the buffers of one call (path_rename's
	// two, fd_readdir's two, poll_oneoff's three).
	wasiCallBuffers = 3
	// wasiCallLocals is the number of i32 locals a wasm64 function
	// making system calls needs: growWindow's two, the window cursor and
	// one per buffer.
	wasiCallLocals = 3 + wasiCallBuffers
)

// wasiCall calls the WASI function index for inst by its parameter list.
func (e *wasmEncoder) wasiCall(inst Inst, params []wasiParam, index uint32) error {
	local := func(op byte, n uint32) {
		e.emit(op)
		e.uleb(uint64(n))
	}
	i32 := func(v uint64) {
		e.emit(0x41)
		e.body = appendWasmSLEB(e.body, int64(v))
	}
	push32 := func(v Value) error {
		if err := e.push(v); err != nil {
			return err
		}
		e.emit(0xa7) // i32.wrap_i64
		return nil
	}
	length := func(p wasiParam) error {
		if p.length >= 0 {
			return push32(inst.Args[p.length])
		}
		i32(p.size)
		return nil
	}
	n, c, cursor := e.i32Locals, e.i32Locals+1, e.i32Locals+2
	slot := make([]uint32, len(params))
	copyBack := false
	if e.memory64 {
		i32(wasiScratch)
		local(0x21, cursor)
		next := cursor + 1
		for i, p := range params {
			if p.buffer == wasiValue {
				continue
			}
			slot[i] = next
			next++
			local(0x20, cursor)
			local(0x21, slot[i])
			local(0x20, cursor)
			if err := length(p); err != nil {
				return err
			}
			i32(7)
			e.emit(0x6a) // i32.add
			i32(^uint64(7))
			e.emit(0x71, 0x6a) // i32.and; i32.add
			local(0x21, cursor)
			copyBack = copyBack || p.buffer == wasiOut
		}
		local(0x20, cursor)
		i32(wasiScratch)
		e.emit(0x6b) // i32.sub
		local(0x21, n)
		e.growWindow()
		for i, p := range params {
			if p.buffer != wasiIn {
				continue
			}
			local(0x20, slot[i])
			if err := e.push(inst.Args[p.operand]); err != nil {
				return err
			}
			if err := length(p); err != nil {
				return err
			}
			e.emit(0xfc, 0x0a, wasiWindow, 0x00) // memory.copy window ← heap
		}
	}
	for i, p := range params {
		switch {
		case p.operand < 0 && p.i64:
			e.iconst(p.value)
		case p.operand < 0:
			i32(p.value)
		case p.buffer != wasiValue && e.memory64:
			local(0x20, slot[i])
		case p.i64:
			if err := e.push(inst.Args[p.operand]); err != nil {
				return err
			}
		default:
			if err := push32(inst.Args[p.operand]); err != nil {
				return err
			}
		}
	}
	e.emit(0x10)
	e.uleb(uint64(index))
	if copyBack {
		local(0x22, c)           // local.tee c: the errno
		e.emit(0x45, 0x04, 0x40) // i32.eqz; if: the call succeeded
		for i, p := range params {
			if p.buffer != wasiOut {
				continue
			}
			if err := e.push(inst.Args[p.operand]); err != nil {
				return err
			}
			local(0x20, slot[i])
			if err := length(p); err != nil {
				return err
			}
			e.emit(0xfc, 0x0a, 0x00, wasiWindow) // memory.copy heap ← window
		}
		e.emit(0x0b) // end
		local(0x20, c)
	}
	if inst.Dst.Kind == NoValue {
		e.emit(0x1a) // drop the errno
		return nil
	}
	e.emit(0xad) // i64.extend_i32_u
	if err := e.localSet(inst.Dst); err != nil {
		return err
	}
	e.iconst(0)
	if err := e.localGet(inst.Dst); err != nil {
		return err
	}
	e.emit(0x7d) // i64.sub: −errno
	return e.localSet(inst.Dst)
}
