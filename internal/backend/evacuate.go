package backend

import (
	"strings"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// Region exit by evacuation (region-arena). A region whose result holds
// no arena address ends with a reset of the arena to the region's mark.
// A region whose result may hold one ends with a call of the runtime
// function hi%region%K (v, mark), K the key of the result's layout
// (evacShape), in place of the reset: it copies the objects of the
// region's arena [mark, top) that v reaches to fresh memory above the
// top, slides the copies down to mark, sets the arena pointer just past
// them and returns v's copy. Everything else the region allocated is
// reclaimed, and the arena ends as if the region had allocated only the
// result.
//
// The copy is type-directed: hi%evac%K (v, slot, lo, bm, delta) copies a
// value of layout K and stores its final address at slot. lo is the mark;
// bm is the forwarding bitmap, one bit per word of [lo, bm) allocated at
// the arena top (an allocation is at the arena pointer, so the bitmap
// starts where the region's arena ends and bounds it); delta is the
// distance the slide moves the copies by, so a copy writes the address it
// will have after the slide. An object outside [lo, bm) — allocated
// before the region, or a constant — is not copied. A copied object's
// block gets its bit set and its first word replaced by its copy's final
// address, so an object reached twice is copied once and sharing
// survives the copy. The last field of a block whose layout is the
// block's own (a list's tail, a tree's right child) is copied by the
// copier's loop rather than a call, so a long list takes no stack.
//
// Peak use of the arena is the region's arena, the bitmap (one word per
// 64 words, and the result slot) and the copies: the allocation grade of
// such a region is three times its body's plus 16 bytes
// (core/resources.go).

const (
	rtRegionPrefix = "hi%region%"
	rtEvacPrefix   = "hi%evac%"
)

// isRegionEvacuation reports whether inst ends a region by evacuation:
// a call of hi%region%K whose second argument is the region's token.
func isRegionEvacuation(inst *Inst) bool {
	return inst.Op == OpCall && len(inst.Args) == 2 && strings.HasPrefix(inst.Target, rtRegionPrefix)
}

// evacKind is how a value of a layout is copied.
type evacKind uint8

const (
	evacWord     evacKind = iota // a word that holds no arena address: never copied
	evacBlock                    // a data block: the tag word when tagged, then the fields
	evacArray                    // a length word, then the elements
	evacString                   // a length word, then the bytes and a NUL
	evacMatrix                   // the rows and columns words, then the elements
	evacSentinel                 // the sentinel, or the payload
)

// evacShape is the layout of values a copier copies.
type evacShape struct {
	kind evacKind
	key  string
	// ctors are an evacBlock's constructors in tag order (one for an
	// untagged block), each its fields' layouts.
	ctors [][]*evacShape
	// elem is an evacArray's element layout and an evacSentinel's
	// payload.
	elem     *evacShape
	sentinel uint64
}

var (
	evacWordShape   = &evacShape{kind: evacWord, key: "w"}
	evacStringShape = &evacShape{kind: evacString, key: "String"}
	evacMatrixShape = &evacShape{kind: evacMatrix, key: "Matrix"}
)

// offset is the distance from an object's block to the value's address:
// an array or a string points at its first element, a matrix at its
// first element after the two dimension words.
func (s *evacShape) offset() uint64 {
	switch s.kind {
	case evacArray, evacString:
		return 8
	case evacMatrix:
		return 16
	}
	return 0
}

// tagged reports whether an evacBlock starts with a tag word.
func (s *evacShape) tagged() bool { return len(s.ctors) > 1 }

// spine is the last field of constructor c whose layout is s itself, or
// −1.
func (s *evacShape) spine(c int) int {
	for j := len(s.ctors[c]) - 1; j >= 0; j-- {
		if s.ctors[c][j] == s {
			return j
		}
	}
	return -1
}

// evacKey is the canonical key of type t: scalars are "w", a data type
// its name with its arguments' keys, a pair "(,)[a,b]", a sum "+[a,b]", a
// function type the closures' data type Fn% (core.Defunctionalize).
// An argument that is not a type is "_"; a type with no layout "?".
func evacKey(t *core.Term, depth int) string {
	t = baseType(t)
	if t == nil || depth > maxLowerDepth {
		return "?"
	}
	switch t.Kind {
	case core.KUnit, core.KType, core.KProp, core.KSProp:
		return "w"
	case core.KSigma:
		if len(t.Binds) == 1 && t.Binds[0] != nil && len(t.Args) == 1 {
			return "(,)[" + evacKey(t.Binds[0].Type, depth+1) + "," + evacKey(t.Args[0], depth+1) + "]"
		}
	case core.KSum:
		if len(t.Args) == 2 {
			return "+[" + evacKey(t.Args[0], depth+1) + "," + evacKey(t.Args[1], depth+1) + "]"
		}
	case core.KPi:
		// A function value is a closure: a constructor of the
		// defunctionalized data type, its fields typed by what they hold.
		return core.FnDataName
	case core.KCon:
		if len(t.Args) == 0 {
			if evacScalar(t.Name) {
				return "w"
			}
			return t.Name
		}
		var sb strings.Builder
		sb.WriteString(t.Name)
		sb.WriteByte('[')
		for i, a := range t.Args {
			if i > 0 {
				sb.WriteByte(',')
			}
			if a != nil && a.IsType() {
				sb.WriteString(evacKey(a, depth+1))
			} else {
				sb.WriteByte('_')
			}
		}
		sb.WriteByte(']')
		return sb.String()
	}
	return "?"
}

// evacScalar reports a built-in type whose values are words holding no
// address.
func evacScalar(name string) bool {
	switch name {
	case "Int", "Nat", "Bool", "Char", "Float", "Unit", "FD":
		return true
	}
	return false
}

// evacShapeOf is the layout of values of type t, registering it and the
// layouts it contains with l; ok is false when some part of t has no
// layout a copier follows (a closure, a channel, a shared array, a
// type variable, a closure that captured a value of unknown type, …).
func (l *dataLayout) evacShapeOf(t *core.Term) (*evacShape, bool) {
	if l.evac == nil {
		l.evac = map[string]*evacShape{}
	}
	e := &evacBuild{l: l, pending: map[string]bool{}}
	s, ok := e.shape(t, 0)
	if !ok {
		for _, k := range e.added {
			delete(l.evac, k)
		}
		return nil, false
	}
	return s, true
}

// evacBuild computes layouts; added lists the keys it registered, which
// a failure removes again (a layout may already refer to them).
type evacBuild struct {
	l       *dataLayout
	added   []string
	pending map[string]bool // unboxed types being resolved
}

func (e *evacBuild) register(s *evacShape) {
	e.l.evac[s.key] = s
	e.added = append(e.added, s.key)
}

func (e *evacBuild) shape(t *core.Term, depth int) (*evacShape, bool) {
	if depth > maxLowerDepth {
		return nil, false
	}
	key := evacKey(t, 0)
	switch {
	case key == "w":
		return evacWordShape, true
	case strings.Contains(key, "?"):
		return nil, false
	}
	if s, ok := e.l.evac[key]; ok {
		return s, true
	}
	if e.pending[key] {
		return nil, false
	}
	t = baseType(t)
	switch t.Kind {
	case core.KSigma:
		if t.Binds[0].Mult == ir.Erased {
			// After monomorphization such a pair is its second component.
			return nil, false
		}
		return e.structural(key, false, depth, t.Binds[0].Type, t.Args[0])
	case core.KSum:
		return e.structural(key, true, depth, t.Args...)
	case core.KPi:
		return e.data(key, &core.Term{Kind: core.KCon, Name: core.FnDataName}, depth)
	case core.KCon:
		switch {
		case t.Name == "String" && len(t.Args) == 0:
			e.register(evacStringShape)
			return evacStringShape, true
		case t.Name == "Matrix" && len(t.Args) == 0:
			e.register(evacMatrixShape)
			return evacMatrixShape, true
		case t.Name == "Array" && len(t.Args) == 1:
			elem, ok := e.shape(t.Args[0], depth+1)
			if !ok {
				return nil, false
			}
			s := &evacShape{kind: evacArray, key: key, elem: elem}
			e.register(s)
			return s, true
		}
		return e.data(key, t, depth)
	}
	return nil, false
}

// structural is the layout of a pair (untagged, its two components) or a
// sum (tagged, one field per injection).
func (e *evacBuild) structural(key string, tagged bool, depth int, parts ...*core.Term) (*evacShape, bool) {
	s := &evacShape{kind: evacBlock, key: key}
	var fields []*evacShape
	for _, p := range parts {
		f, ok := e.shape(p, depth+1)
		if !ok {
			return nil, false
		}
		if tagged {
			s.ctors = append(s.ctors, []*evacShape{f})
		} else {
			fields = append(fields, f)
		}
	}
	if !tagged {
		s.ctors = [][]*evacShape{fields}
	}
	e.register(s)
	return s, true
}

// data is the layout of the data type instance t by its representation
// (data.go).
func (e *evacBuild) data(key string, t *core.Term, depth int) (*evacShape, bool) {
	d := e.l.decls[t.Name]
	if d == nil || len(d.Params) != len(t.Args) || len(d.Ctors) == 0 {
		return nil, false
	}
	r := e.l.byCtor[d.Ctors[0].Name]
	if r == nil {
		return nil, false
	}
	env := map[string]*core.Term{}
	for j, p := range d.Params {
		if p != nil {
			env[p.Name] = t.Args[j]
		}
	}
	// fields is a constructor's fields: before monomorphization it first
	// binds the type's parameters, which are words.
	fields := func(c *core.Ctor) ([]*core.Term, bool) {
		fs, _ := ctorFields(c.Type)
		if len(fs) < len(d.Params) {
			return nil, false
		}
		out := make([]*core.Term, len(fs))
		for i, f := range fs {
			if i < len(d.Params) {
				out[i] = &core.Term{Kind: core.KType}
			} else {
				out[i] = substType(f, env, 0)
			}
		}
		return out, true
	}
	switch r.kind {
	case reprEnum, reprPacked:
		return evacWordShape, true
	case reprUnboxed:
		fs, ok := fields(d.Ctors[0])
		if len(d.Ctors) != 1 || !ok || len(fs) != 1 {
			return nil, false
		}
		e.pending[key] = true
		s, ok := e.shape(fs[0], depth+1)
		delete(e.pending, key)
		return s, ok
	case reprSentinel:
		var payload *core.Term
		for _, c := range d.Ctors {
			fs, ok := fields(c)
			switch {
			case !ok || len(fs) > 1:
				return nil, false
			case len(fs) == 1 && payload != nil:
				return nil, false
			case len(fs) == 1:
				payload = fs[0]
			}
		}
		if payload == nil || len(d.Ctors) != 2 {
			return nil, false
		}
		s := &evacShape{kind: evacSentinel, key: key, sentinel: r.sentinel}
		e.register(s)
		p, ok := e.shape(payload, depth+1)
		if !ok {
			return nil, false
		}
		if p.kind == evacWord {
			s.kind = evacWord
			return evacWordShape, true
		}
		s.elem = p
		return s, true
	case reprBoxed:
		s := &evacShape{kind: evacBlock, key: key}
		e.register(s)
		for _, name := range r.ctors {
			c := ctorDecl(d, name)
			if c == nil {
				return nil, false
			}
			fs, ok := fields(c)
			if !ok {
				return nil, false
			}
			shapes := make([]*evacShape, len(fs))
			for j, f := range fs {
				if shapes[j], ok = e.shape(f, depth+1); !ok {
					return nil, false
				}
			}
			s.ctors = append(s.ctors, shapes)
		}
		return s, true
	}
	return nil, false
}

// ctorDecl is the constructor of d named name.
func ctorDecl(d *core.Decl, name string) *core.Ctor {
	for _, c := range d.Ctors {
		if c != nil && c.Name == name {
			return c
		}
	}
	return nil
}

// substType replaces the type variables env binds in type t; a binder
// shadows the variable it binds.
func substType(t *core.Term, env map[string]*core.Term, depth int) *core.Term {
	if t == nil || len(env) == 0 || depth > maxLowerDepth {
		return t
	}
	if t.Kind == core.KVar {
		if r, ok := env[t.Name]; ok {
			return r
		}
		return t
	}
	if len(t.Args) == 0 && len(t.Binds) == 0 {
		return t
	}
	inner := env
	out := *t
	if len(t.Binds) > 0 {
		out.Binds = make([]*core.Binding, len(t.Binds))
		for i, b := range t.Binds {
			if b == nil {
				continue
			}
			nb := *b
			nb.Type = substType(b.Type, inner, depth+1)
			out.Binds[i] = &nb
			if _, ok := inner[b.Name]; ok {
				if len(inner) == len(env) {
					inner = make(map[string]*core.Term, len(env))
					for k, v := range env {
						inner[k] = v
					}
				}
				delete(inner, b.Name)
			}
		}
	}
	out.Args = make([]*core.Term, len(t.Args))
	for i, a := range t.Args {
		out.Args[i] = substType(a, inner, depth+1)
	}
	return &out
}

// regionKeeps reports whether a region whose body has type ty keeps its
// arena memory, so it takes no mark and has no exit: when the result has
// no layout a copier follows, or holds arena memory on wasi-threads
// (FeatureThreads), whose per-thread arenas are chunks of one shared
// memory — an arena that moved to a fresh chunk inside the region would
// slide the copies down to a mark whose chunk may end before they do,
// into another thread's chunk. Build and the reference lowering share it.
func (b *builder) regionKeeps(ty *core.Term) bool {
	s, ok := b.data.evacShapeOf(ty)
	return !ok || s.kind != evacWord && b.data.cpu.Has(FeatureThreads)
}

// regionExit ends the region entered at mark whose body evaluated to
// result, of type ty (one regionKeeps refuses): a reset when the result
// holds no arena address, the evacuation hi%region%K otherwise. It
// returns the region's value. Build and the reference lowering share it.
func (b *builder) regionExit(mark, result Value, ty *core.Term) Value {
	s, _ := b.data.evacShapeOf(ty)
	if s.kind == evacWord {
		b.emit(OpRegionExit, Value{}, mark, Value{})
		b.regionResets++
		return result
	}
	dst := b.newVReg()
	b.emitCall(dst, rtRegionPrefix+s.key, []Value{result, mark})
	b.regionResets++
	return dst
}

// evacRuntimeFunction builds the evacuation runtime function name of a
// layout l registered; ok is false for another name.
func evacRuntimeFunction(name string, l *dataLayout) (Function, bool) {
	if key, ok := strings.CutPrefix(name, rtRegionPrefix); ok {
		if s := l.evac[key]; s != nil && s.kind != evacWord {
			return buildRegionEvacuation(name, s), true
		}
		return Function{}, false
	}
	if key, ok := strings.CutPrefix(name, rtEvacPrefix); ok {
		if s := l.evac[key]; s != nil && s.kind != evacWord {
			return buildEvacCopier(name, s), true
		}
	}
	return Function{}, false
}

func evacBindings(names ...string) []*core.Binding {
	out := make([]*core.Binding, len(names))
	for i, n := range names {
		out[i] = &core.Binding{Name: n}
	}
	return out
}

// buildRegionEvacuation builds hi%region%K (v, mark): the bitmap of
// ⌈(top − mark)/512⌉ zeroed words and the result slot after it, the copy
// of v, the slide of the copies down to mark and the reset past them.
func buildRegionEvacuation(name string, s *evacShape) Function {
	b := newBuilder(name, evacBindings("v", "mark"), Facts{})
	v, lo := b.env["v"], b.env["mark"]
	hi := b.newVReg()
	b.emit(OpHeapMark, hi, Value{}, Value{})
	span := b.op(OpSub, hi, lo)
	round := b.op(OpAdd, span, immValue(511))
	nb := b.op(OpSar, round, immValue(9))
	words := b.op(OpAdd, nb, immValue(1))
	bm := b.newVReg()
	b.emit(OpAlloc, bm, words, Value{})
	b.countedLoop(nb, func(k Value) {
		b.emit(OpStore, Value{}, bm, k).C = immValue(0)
	})
	off := b.op(OpShl, nb, immValue(3))
	slot := b.op(OpAdd, bm, off)
	base := b.newVReg()
	b.emit(OpHeapMark, base, Value{}, Value{})
	delta := b.op(OpSub, base, lo)
	b.emitCall(b.newVReg(), rtEvacPrefix+s.key, []Value{v, slot, lo, bm, delta})
	r := b.newVReg()
	b.emit(OpLoad, r, slot, immValue(0))
	end := b.newVReg()
	b.emit(OpHeapMark, end, Value{}, Value{})
	moved := b.op(OpSub, end, base)
	n := b.op(OpSar, moved, immValue(3))
	b.countedLoop(n, func(k Value) {
		x := b.newVReg()
		b.emit(OpLoad, x, base, k)
		b.emit(OpStore, Value{}, lo, k).C = x
	})
	top := b.op(OpAdd, lo, moved)
	b.emit(OpHeapReset, Value{}, top, Value{})
	b.ret(r)
	return *b.fn
}

// evacCopier is the state of a copier being built: its parameters, the
// loop's head and the phis of the object and slot it copies.
type evacCopier struct {
	b                           *builder
	s                           *evacShape
	lo, bm, delta               Value
	loop                        string
	cur, at, blk, word, wa, bit Value
}

// buildEvacCopier builds hi%evac%K (v, slot, lo, bm, delta) for layout s.
func buildEvacCopier(name string, s *evacShape) Function {
	b := newBuilder(name, evacBindings("v", "slot", "lo", "bm", "delta"), Facts{})
	c := &evacCopier{b: b, s: s, lo: b.env["lo"], bm: b.env["bm"], delta: b.env["delta"]}
	v, slot := b.env["v"], b.env["slot"]
	if s.kind == evacSentinel {
		// The sentinel is no address; anything else is the payload.
		keep, payload := b.branch(CondEq, v, immValue(s.sentinel), "evac_keep", "evac_payload")
		b.enter(keep)
		b.emit(OpStore, Value{}, slot, immValue(0)).C = v
		b.ret(immValue(0))
		b.enter(payload)
		b.emitCall(b.newVReg(), rtEvacPrefix+s.elem.key, []Value{v, slot, c.lo, c.bm, c.delta})
		b.ret(immValue(0))
		return *b.fn
	}
	entry := b.current().Label
	c.loop = b.addBlock("evac_loop")
	b.current().Term = Term{Kind: TermBranch, Then: c.loop}
	b.enter(c.loop)
	c.cur, c.at = b.newVReg(), b.newVReg()
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: c.cur, Phi: []PhiArg{{Pred: entry, Value: v}}},
		Inst{Op: OpPhi, Dst: c.at, Phi: []PhiArg{{Pred: entry, Value: slot}}})
	c.blk = c.cur
	if off := s.offset(); off != 0 {
		c.blk = b.op(OpSub, c.cur, immValue(off))
	}
	// Outside [lo, bm): kept as it is.
	keep, above := b.branch(CondLt, c.blk, c.lo, "evac_keep", "evac_above")
	b.enter(above)
	inside := b.addBlock("evac_inside")
	b.current().Term = Term{Kind: TermIf, Cmp: CondGe, A: c.blk, B: c.bm, Then: keep, Else: inside}
	b.enter(inside)
	index := b.op(OpSub, c.blk, c.lo)
	w := b.op(OpSar, index, immValue(3))
	wi := b.op(OpSar, w, immValue(6))
	wb := b.op(OpShl, wi, immValue(3))
	c.wa = b.op(OpAdd, c.bm, wb)
	bn := b.op(OpAnd, w, immValue(63))
	c.bit = b.op(OpShl, immValue(1), bn)
	c.word = b.newVReg()
	b.emit(OpLoad, c.word, c.wa, immValue(0))
	seen := b.op(OpAnd, c.word, c.bit)
	forward, copied := b.branch(CondNZ, seen, Value{}, "evac_forward", "evac_copy")
	b.enter(keep)
	b.emit(OpStore, Value{}, c.at, immValue(0)).C = c.cur
	b.ret(immValue(0))
	b.enter(forward)
	moved := b.newVReg()
	b.emit(OpLoad, moved, c.blk, immValue(0))
	b.emit(OpStore, Value{}, c.at, immValue(0)).C = moved
	b.ret(immValue(0))
	b.enter(copied)
	mark := b.op(OpOr, c.word, c.bit)
	b.emit(OpStore, Value{}, c.wa, immValue(0)).C = mark
	switch s.kind {
	case evacBlock:
		if !s.tagged() {
			c.ctor(0, 0)
			break
		}
		tag := b.newVReg()
		b.emit(OpLoad, tag, c.blk, immValue(0))
		for k := range s.ctors {
			if k == len(s.ctors)-1 {
				c.ctor(k, 1)
				break
			}
			this, next := b.branch(CondEq, tag, immValue(uint64(k)), "evac_ctor", "evac_tag")
			b.enter(this)
			c.ctor(k, 1)
			b.enter(next)
		}
	case evacArray:
		n := b.newVReg()
		b.emit(OpLoad, n, c.blk, immValue(0))
		arr := c.copyWords(b.op(OpAdd, n, immValue(1)))
		if s.elem.kind != evacWord {
			b.countedLoop(n, func(k Value) {
				y := b.newVReg()
				b.emit(OpLoad, y, arr, k)
				at := b.op(OpAdd, arr, b.op(OpShl, k, immValue(3)))
				c.call(s.elem, y, at)
			})
		}
		b.ret(immValue(0))
	case evacString:
		n := b.newVReg()
		b.emit(OpLoad, n, c.blk, immValue(0))
		c.copyWords(b.op(OpAdd, b.stringWords(n), immValue(1)))
		b.ret(immValue(0))
	case evacMatrix:
		rows, cols := b.newVReg(), b.newVReg()
		b.emit(OpLoad, rows, c.blk, immValue(0))
		b.emit(OpLoad, cols, c.blk, immValue(1))
		c.copyWords(b.op(OpAdd, b.op(OpMul, rows, cols), immValue(2)))
		b.ret(immValue(0))
	}
	return *b.fn
}

// copyWords copies the object's block of n words, records the copy's
// final address as the block's forwarding word and at the slot, and
// returns the copy's value address (where it is before the slide).
func (c *evacCopier) copyWords(n Value) Value {
	b := c.b
	dst := b.newVReg()
	b.emit(OpAlloc, dst, n, Value{})
	b.countedLoop(n, func(k Value) {
		x := b.newVReg()
		b.emit(OpLoad, x, c.blk, k)
		b.emit(OpStore, Value{}, dst, k).C = x
	})
	value := b.op(OpAdd, dst, immValue(c.s.offset()))
	final := b.op(OpSub, value, c.delta)
	b.emit(OpStore, Value{}, c.blk, immValue(0)).C = final
	b.emit(OpStore, Value{}, c.at, immValue(0)).C = final
	return value
}

// ctor copies a block of constructor k, its fields after tagWords tag
// words: the words, then each address field by its copier, the spine
// field by the next round of the loop.
func (c *evacCopier) ctor(k, tagWords int) {
	b := c.b
	fields := c.s.ctors[k]
	n := tagWords + len(fields)
	dst := b.newVReg()
	b.emit(OpAlloc, dst, immValue(uint64(n)), Value{})
	for i := range n {
		x := b.newVReg()
		b.emit(OpLoad, x, c.blk, immValue(uint64(i)))
		b.emit(OpStore, Value{}, dst, immValue(uint64(i))).C = x
	}
	final := b.op(OpSub, dst, c.delta)
	b.emit(OpStore, Value{}, c.blk, immValue(0)).C = final
	b.emit(OpStore, Value{}, c.at, immValue(0)).C = final
	spine := c.s.spine(k)
	for j, f := range fields {
		if f.kind == evacWord || j == spine {
			continue
		}
		y := b.newVReg()
		b.emit(OpLoad, y, dst, immValue(uint64(tagWords+j)))
		c.call(f, y, b.op(OpAdd, dst, immValue(uint64(8*(tagWords+j)))))
	}
	if spine < 0 {
		b.ret(immValue(0))
		return
	}
	next := b.newVReg()
	b.emit(OpLoad, next, dst, immValue(uint64(tagWords+spine)))
	at := b.op(OpAdd, dst, immValue(uint64(8*(tagWords+spine))))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: c.loop}
	head := b.fn.Blocks[b.blockIdx[c.loop]].Insts
	head[0].Phi = append(head[0].Phi, PhiArg{Pred: latch, Value: next})
	head[1].Phi = append(head[1].Phi, PhiArg{Pred: latch, Value: at})
}

// call copies y, of layout f, into the slot at.
func (c *evacCopier) call(f *evacShape, y, at Value) {
	c.b.emitCall(c.b.newVReg(), rtEvacPrefix+f.key, []Value{y, at, c.lo, c.bm, c.delta})
}
