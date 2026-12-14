package backend

// Wasm has no PC: the constant pool is an active data segment at address
// 0 of linear memory, followed by the zero-initialized writable data and
// then the arena, so a constant's address is a constant and OpDataAddr
// becomes a move of it.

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
// of the constant's address; functions without one are shared, not
// copied.
func wasmResolveData(m *Module, funcs []Function) ([]Function, error) {
	var out []Function
	for fi := range funcs {
		fn := &funcs[fi]
		uses := false
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				uses = uses || fn.Blocks[bi].Insts[ii].Op == OpDataAddr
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
				if inst.Op != OpDataAddr {
					continue
				}
				sym, ok := m.rodata.symbol(inst.Target)
				if !ok {
					return nil, errUnknownConstant(fn.Name, inst.Target)
				}
				*inst = Inst{Op: OpMov, Dst: inst.Dst, A: immediate(uint64(sym.Offset)), pos: inst.pos, scope: inst.scope}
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
// active segment at address 0 (nil when there are no constants).
func wasmDataSection(m *Module, memory64 bool) []byte {
	if m.rodata == nil || len(m.rodata.bytes) == 0 {
		return nil
	}
	data := []byte{1, 0}
	if memory64 {
		data = append(data, 0x42, 0x00, 0x0b) // i64.const 0
	} else {
		data = append(data, 0x41, 0x00, 0x0b) // i32.const 0
	}
	data = appendUleb(data, uint64(len(m.rodata.bytes)))
	return append(data, m.rodata.bytes...)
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
