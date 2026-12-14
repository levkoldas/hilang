package backend

// Strings are UTF-8 byte sequences in the arena (literals: in the constant
// pool, with the same layout): a length word, then the
// bytes packed eight to a word and always followed by a NUL, so a string is
// also a C string (paths go to open unchanged). A string value is the
// address of its first byte, as an array value is the address of its first
// element, and the length sits in the word before it.

// stringWords is the number of data words a string of n bytes occupies:
// ⌈(n+1)/8⌉, which leaves room for the NUL.
func (b *builder) stringWords(n Value) Value {
	words := b.newVReg()
	b.emit(OpAdd, words, n, immValue(8))
	shifted := b.newVReg()
	b.emit(OpSar, shifted, words, immValue(3))
	return shifted
}

// newString allocates an uninitialized string of n ≥ 0 bytes whose last
// data word, and so its NUL, is zero.
func (b *builder) newString(n Value) Value {
	words := b.stringWords(n)
	total := b.newVReg()
	b.emit(OpAdd, total, words, immValue(1))
	block := b.newVReg()
	b.emit(OpAlloc, block, total, Value{})
	b.emit(OpStore, Value{}, block, immValue(0)).C = n
	data := b.newVReg()
	b.emit(OpAdd, data, block, immValue(8))
	b.emit(OpStore, Value{}, block, words).C = immValue(0)
	return data
}

// stringLiteral is the address of text in the module's constant pool,
// laid out as an arena string (rodataPool.stringSymbol). Strings are never
// written after they are built, so a literal costs one PC-relative
// address computation and no allocation.
func (b *builder) stringLiteral(text string) Value {
	v := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpDataAddr, Dst: v, Target: b.data.rodata.stringSymbol(text)})
	return v
}

func (b *builder) stringLen(s Value) Value {
	n := b.newVReg()
	b.emit(OpLoad, n, s, immValue(^uint64(0)))
	return n
}

// copyBytes copies n bytes from src+from to dst+to.
func (b *builder) copyBytes(dst, to, src, from, n Value) {
	b.countedLoop(n, func(k Value) {
		at, byteValue, out := b.newVReg(), b.newVReg(), b.newVReg()
		b.emit(OpAdd, at, from, k)
		b.emit(OpLoadByte, byteValue, src, at)
		b.emit(OpAdd, out, to, k)
		b.emit(OpStoreByte, Value{}, dst, out).C = byteValue
	})
}

// foldLoop emits acc := init; for k in [0, n): acc = step(k, acc), and
// returns the final acc.
func (b *builder) foldLoop(n, init Value, step func(k, acc Value) Value) Value {
	pre := b.current().Label
	head := b.addBlock("fold_head")
	bodyLabel := b.addBlock("fold_body")
	exit := b.addBlock("fold_exit")
	k, acc, next := b.newVReg(), b.newVReg(), b.newVReg()
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.curIdx = b.blockIdx[head]
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: k, Phi: []PhiArg{{Pred: pre, Value: immValue(0)}}},
		Inst{Op: OpPhi, Dst: acc, Phi: []PhiArg{{Pred: pre, Value: init}}})
	b.current().Term = Term{Kind: TermIf, Cmp: CondLt, A: k, B: n, Then: bodyLabel, Else: exit}
	b.curIdx = b.blockIdx[bodyLabel]
	stepped := step(k, acc)
	b.emit(OpAdd, next, k, immValue(1))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}
	h := b.fn.Blocks[b.blockIdx[head]].Insts
	h[0].Phi = append(h[0].Phi, PhiArg{Pred: latch, Value: next})
	h[1].Phi = append(h[1].Phi, PhiArg{Pred: latch, Value: stepped})
	b.curIdx = b.blockIdx[exit]
	return acc
}

// lowerString lowers the string and file builtins; ok is false for other
// names.
func (b *builder) lowerString(name string, args []Value) (Value, bool) {
	switch name {
	case "string_len":
		return b.stringLen(args[0]), true
	case "string_byte":
		n := b.stringLen(args[0])
		b.trapUnless(CondGe, args[1], immValue(0), "byte_lo")
		b.trapUnless(CondLt, args[1], n, "byte_hi")
		v := b.newVReg()
		b.emit(OpLoadByte, v, args[0], args[1])
		return v, true
	case "string_concat":
		la, lb := b.stringLen(args[0]), b.stringLen(args[1])
		n := b.newVReg()
		b.emit(OpAdd, n, la, lb)
		d := b.newString(n)
		b.copyBytes(d, immValue(0), args[0], immValue(0), la)
		b.copyBytes(d, la, args[1], immValue(0), lb)
		return d, true
	case "string_slice":
		s, i, j := args[0], args[1], args[2]
		b.trapUnless(CondGe, i, immValue(0), "slice_lo")
		b.trapUnless(CondLe, i, j, "slice_order")
		b.trapUnless(CondLe, j, b.stringLen(s), "slice_hi")
		n := b.newVReg()
		b.emit(OpSub, n, j, i)
		d := b.newString(n)
		b.copyBytes(d, immValue(0), s, i, n)
		return d, true
	case "string_eq":
		// Branch-free over the bytes: OR of the XORs when the lengths agree.
		la, lb := b.stringLen(args[0]), b.stringLen(args[1])
		same := b.newVReg()
		b.emit(OpSetEq, same, la, lb)
		n := b.newVReg()
		b.current().Insts = append(b.current().Insts, Inst{Op: OpSelect, Cmp: CondNZ, Dst: n, A: same, C: la, D: immValue(0)})
		diff := b.foldLoop(n, immValue(0), func(k, acc Value) Value {
			x, y, d, next := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
			b.emit(OpLoadByte, x, args[0], k)
			b.emit(OpLoadByte, y, args[1], k)
			b.emit(OpXor, d, x, y)
			b.emit(OpOr, next, acc, d)
			return next
		})
		zero, eq := b.newVReg(), b.newVReg()
		b.emit(OpSetEq, zero, diff, immValue(0))
		b.emit(OpAnd, eq, zero, same)
		return eq, true
	case "print_string":
		n := b.stringLen(args[0])
		b.emitCall(b.newVReg(), rtOut, []Value{immValue(1), args[0], n})
		return n, true
	case "file_open":
		// open(path) → fd, or −1 on any failure (failure codes differ
		// between platforms).
		fd := b.newVReg()
		b.blockSys(fd, sysOpen, args[0], b.stringLen(args[0]))
		return b.clampFailure(fd), true
	case "file_close":
		r := b.newVReg()
		b.blockSys(r, sysClose, args[0])
		return b.clampFailure(r), true
	case "file_read":
		// Up to n bytes into a fresh string, whose unused tail goes back
		// to the arena at once; a failed read reads nothing.
		fd, limit := args[0], args[1]
		b.trapUnless(CondGe, limit, immValue(0), "read_length")
		d := b.newString(limit)
		got, count := b.newVReg(), b.newVReg()
		b.blockSys(got, sysRead, fd, d, limit)
		b.current().Insts = append(b.current().Insts, Inst{Op: OpSelect, Cmp: CondLt, Dst: count, A: got, B: immValue(0), C: immValue(0), D: got})
		b.emit(OpStore, Value{}, d, immValue(^uint64(0))).C = count
		b.emit(OpStoreByte, Value{}, d, count).C = immValue(0)
		words := b.stringWords(count)
		end := b.newVReg()
		b.emit(OpShl, end, words, immValue(3))
		top := b.newVReg()
		b.emit(OpAdd, top, d, end)
		b.emit(OpHeapReset, Value{}, top, Value{})
		return d, true
	}
	return Value{}, false
}

// clampFailure maps every negative system call result to −1.
func (b *builder) clampFailure(r Value) Value {
	out := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpSelect, Cmp: CondLt, Dst: out, A: r, B: immValue(0), C: immValue(^uint64(0)), D: r})
	return out
}
