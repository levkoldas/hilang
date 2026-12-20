package backend

import "fmt"

// Wasm has no PC: the constant pool is an active data segment at address
// 0 of linear memory (a passive one the entry copies there on
// wasi-threads, wasmDataInit), followed by the zero-initialized writable
// data and then the arena, so a constant's address is a constant and OpDataAddr
// becomes a move of it. A function's code address is likewise its slot
// in the funcref table (wasmTableSlots), and OpFuncAddr a move of that.

// wasmRodataEnd is where the arena starts: after the constant pool,
// aligned to a word, and the zero-initialized writable data that follows
// it (rodataPool.bssBase).
func wasmRodataEnd(m *Module) int64 {
	if m.rodata == nil {
		return 0
	}
	return int64(m.rodata.bssBase() + m.rodata.bssSize)
}

// wasmResolveData returns funcs with every OpDataAddr replaced by a move
// of the constant's address and every OpFuncAddr by a move of the
// function's table slot; functions without one are shared, not copied.
func wasmResolveData(m *Module, funcs []Function) ([]Function, error) {
	slots := wasmTableSlots(funcs)
	var out []Function
	for fi := range funcs {
		fn := &funcs[fi]
		uses := false
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				op := fn.Blocks[bi].Insts[ii].Op
				uses = uses || op == OpDataAddr || op == OpFuncAddr
			}
		}
		if !uses {
			continue
		}
		if out == nil {
			out = append([]Function(nil), funcs...)
		}
		copyFn := *fn
		copyFn.Blocks = make([]Block, len(fn.Blocks))
		for bi, b := range fn.Blocks {
			b.Insts = append([]Inst(nil), b.Insts...)
			for ii := range b.Insts {
				inst := &b.Insts[ii]
				var addr uint64
				switch inst.Op {
				case OpDataAddr:
					sym, ok := m.rodata.symbol(inst.Target)
					if !ok {
						return nil, errUnknownConstant(fn.Name, inst.Target)
					}
					addr = uint64(sym.Offset)
				case OpFuncAddr:
					slot, ok := slots[inst.Target]
					if !ok {
						return nil, fmt.Errorf("backend: wasm: %s takes the address of %s, which the module does not define", fn.Name, inst.Target)
					}
					addr = uint64(slot)
				default:
					continue
				}
				*inst = Inst{Op: OpMov, Dst: inst.Dst, A: immediate(addr), pos: inst.pos, scope: inst.scope}
			}
			copyFn.Blocks[bi] = b
		}
		out[fi] = copyFn
	}
	if out == nil {
		return funcs, nil
	}
	return out, nil
}

// wasmDataSection is the data section holding the constant pool as one
// active segment at address 0, or as one passive segment when passive
// (nil when there are no constants).
func wasmDataSection(m *Module, memory64, passive bool) []byte {
	if m.rodata == nil || len(m.rodata.bytes) == 0 {
		return nil
	}
	var data []byte
	switch {
	case passive:
		data = []byte{1, 1}
	case memory64:
		data = []byte{1, 0, 0x42, 0x00, 0x0b} // i64.const 0
	default:
		data = []byte{1, 0, 0x41, 0x00, 0x0b} // i32.const 0
	}
	data = appendUleb(data, uint64(len(m.rodata.bytes)))
	return append(data, m.rodata.bytes...)
}

// wasmDataInit is the code with which the entry of a wasi-threads module
// copies the passive constant segment of size bytes to address 0 and
// drops it: instantiating the module for each thread leaves the shared
// memory as it is, so only _start initializes it, once.
func wasmDataInit(size int) []byte {
	code := []byte{0x41, 0x00, 0x41, 0x00, 0x41} // i32.const 0 (dest); i32.const 0 (offset); i32.const size
	code = appendWasmSLEB(code, int64(size))
	return append(code, 0xfc, 0x08, 0x00, 0x00, 0xfc, 0x09, 0x00) // memory.init 0 0; data.drop 0
}

func appendUleb(b []byte, v uint64) []byte {
	for {
		c := byte(v & 0x7f)
		v >>= 7
		if v == 0 {
			return append(b, c)
		}
		b = append(b, c|0x80)
	}
}
