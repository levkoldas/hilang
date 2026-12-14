package backend

import (
	"fmt"
	"math/bits"
	"strconv"

	"hilang/internal/core"
)

// Algebraic data values are machine words. Each data type gets the
// cheapest representation its declaration and representation hint allow:
//
//	enum      every constructor nullary: the value is its tag (tag-minimize:
//	          no payload, tags 0..k−1)
//	unboxed   one constructor with one field (or @[repr(unboxed)]): the
//	          field itself (unbox)
//	sentinel  @[repr(sentinel, n)]: the nullary constructor is n, the unary
//	          one its payload, which the kernel proved never equals n
//	          (sentinel-repr)
//	packed    @[repr(packed, b)]: tag and Int fields in one word, each
//	          field in its proved bit range
//	boxed     otherwise an arena block of the fields, preceded by a tag
//	          word only when the type has more than one constructor
//	          (tag-minimize)
type reprKind uint8

const (
	reprEnum reprKind = iota
	reprUnboxed
	reprSentinel
	reprPacked
	reprBoxed
)

type dataRepr struct {
	kind     reprKind
	ctors    []string // declaration order; index = tag
	arity    map[string]int
	sentinel uint64
	tagBits  int
	share    int
	signed   map[string][]bool // packed: per constructor, per field
}

func (r *dataRepr) tagged() bool { return len(r.ctors) > 1 }

func (r *dataRepr) tagOf(ctor string) int {
	for i, c := range r.ctors {
		if c == ctor {
			return i
		}
	}
	return -1
}

// dataLayout maps constructor names to their type's representation.
type dataLayout struct {
	byCtor map[string]*dataRepr
	counts map[reprKind]int
	// rodata is the module's constant pool, shared by every function;
	// spans numbers the source spans instructions come from.
	rodata rodataPool
	spans  spanTable
}

func buildDataLayout(md core.ModuleData) (*dataLayout, error) {
	l := &dataLayout{byCtor: map[string]*dataRepr{}, counts: map[reprKind]int{}}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "data" || len(d.Ctors) == 0 {
			continue
		}
		hint, err := core.ReprOf(d)
		if err != nil {
			return nil, err
		}
		r := &dataRepr{arity: map[string]int{}}
		nullary := true
		for _, c := range d.Ctors {
			fields, _ := ctorFields(c.Type)
			r.ctors = append(r.ctors, c.Name)
			r.arity[c.Name] = len(fields)
			if len(fields) > 0 {
				nullary = false
			}
		}
		switch {
		case hint != nil && hint.Kind == "sentinel":
			r.kind, r.sentinel = reprSentinel, uint64(hint.Value)
		case hint != nil && hint.Kind == "packed":
			r.kind = reprPacked
			r.tagBits = bits.Len(uint(len(d.Ctors) - 1))
			r.signed = map[string][]bool{}
			maxFields := 0
			for _, c := range d.Ctors {
				if n := r.arity[c.Name]; n > maxFields {
					maxFields = n
				}
			}
			if maxFields > 0 {
				r.share = (int(hint.Value) - r.tagBits) / maxFields
			}
			for _, c := range d.Ctors {
				fields, _ := ctorFields(c.Type)
				for _, f := range fields {
					r.signed[c.Name] = append(r.signed[c.Name], !core.ProvesNonNegative(f))
				}
			}
		case nullary:
			r.kind = reprEnum
		case len(d.Ctors) == 1 && r.arity[d.Ctors[0].Name] == 1, hint != nil && hint.Kind == "unboxed":
			r.kind = reprUnboxed
		default:
			r.kind = reprBoxed
		}
		l.counts[r.kind]++
		for _, c := range d.Ctors {
			l.byCtor[c.Name] = r
		}
	}
	return l, nil
}

func ctorFields(t *core.Term) ([]*core.Term, *core.Term) {
	var fields []*core.Term
	for t != nil && t.Kind == core.KPi && len(t.Binds) > 0 && len(t.Args) > 0 {
		fields = append(fields, t.Binds[0].Type)
		t = t.Args[0]
	}
	return fields, t
}

// construct builds the value of ctor applied to args.
func (b *builder) construct(ctor string, args []Value) (Value, error) {
	r := b.data.byCtor[ctor]
	if len(args) != r.arity[ctor] {
		return Value{}, fmt.Errorf("backend: constructor %s takes %d fields", ctor, r.arity[ctor])
	}
	tag := uint64(r.tagOf(ctor))
	switch r.kind {
	case reprEnum:
		return immValue(tag), nil
	case reprUnboxed:
		return args[0], nil
	case reprSentinel:
		if len(args) == 0 {
			return immValue(r.sentinel), nil
		}
		return args[0], nil
	case reprPacked:
		word := Value(immValue(tag))
		mask := uint64(1)<<uint(r.share) - 1
		for i, a := range args {
			field, shifted, next := b.newVReg(), b.newVReg(), b.newVReg()
			b.emit(OpAnd, field, a, immValue(mask))
			b.emit(OpShl, shifted, field, immValue(uint64(r.tagBits+i*r.share)))
			b.emit(OpOr, next, word, shifted)
			word = next
		}
		return word, nil
	}
	words := len(args)
	if r.tagged() {
		words++
	}
	block := b.newVReg()
	b.emit(OpAlloc, block, immValue(uint64(words)), Value{})
	at := 0
	if r.tagged() {
		b.emit(OpStore, Value{}, block, immValue(0)).C = immValue(tag)
		at = 1
	}
	for i, a := range args {
		b.emit(OpStore, Value{}, block, immValue(uint64(at+i))).C = a
	}
	return block, nil
}

// field extracts field i of a value known to be built by ctor.
func (b *builder) field(ctor string, v Value, i int) Value {
	r := b.data.byCtor[ctor]
	switch r.kind {
	case reprUnboxed, reprSentinel:
		return v
	case reprPacked:
		out := b.newVReg()
		lo := r.tagBits + i*r.share
		if r.signed[ctor][i] {
			up := b.newVReg()
			b.emit(OpShl, up, v, immValue(uint64(64-lo-r.share)))
			b.emit(OpSar, out, up, immValue(uint64(64-r.share)))
			return out
		}
		shifted := b.newVReg()
		b.emit(OpSar, shifted, v, immValue(uint64(lo)))
		b.emit(OpAnd, out, shifted, immValue(uint64(1)<<uint(r.share)-1))
		return out
	}
	at := i
	if r.tagged() {
		at++
	}
	out := b.newVReg()
	b.emit(OpLoad, out, v, immValue(uint64(at)))
	return out
}

// testCtor branches to fail unless v was built by ctor.
func (b *builder) testCtor(ctor string, v Value, fail string) {
	r := b.data.byCtor[ctor]
	ok := b.addBlock("is_" + ctor)
	var a, x Value
	cmp := CondEq
	switch r.kind {
	case reprUnboxed:
		b.current().Term = Term{Kind: TermBranch, Then: ok}
		b.curIdx = b.blockIdx[ok]
		return
	case reprEnum:
		a, x = v, immValue(uint64(r.tagOf(ctor)))
	case reprSentinel:
		a, x = v, immValue(r.sentinel)
		if r.arity[ctor] > 0 {
			cmp = CondNe
		}
	case reprPacked:
		tag := b.newVReg()
		b.emit(OpAnd, tag, v, immValue(uint64(1)<<uint(r.tagBits)-1))
		a, x = tag, immValue(uint64(r.tagOf(ctor)))
	default:
		if !r.tagged() {
			b.current().Term = Term{Kind: TermBranch, Then: ok}
			b.curIdx = b.blockIdx[ok]
			return
		}
		tag := b.newVReg()
		b.emit(OpLoad, tag, v, immValue(0))
		a, x = tag, immValue(uint64(r.tagOf(ctor)))
	}
	b.current().Term = Term{Kind: TermIf, Cmp: cmp, A: a, B: x, Then: ok, Else: fail}
	b.curIdx = b.blockIdx[ok]
}

// matchPattern emits the tests of pat against v, branching to fail on a
// mismatch, and records bindings for the caller to unwind after the arm.
func (b *builder) matchPattern(pat *core.Pattern, v Value, fail string) error {
	switch pat.Kind {
	case core.PatVar:
		if pat.Name != "" {
			b.patternBindings = append(b.patternBindings, bindValue(b.env, pat.Name, v))
		}
		return nil
	case core.PatWildcard:
		return nil
	case core.PatLiteral, core.PatInl, core.PatInr:
		var value uint64
		switch pat.Kind {
		case core.PatLiteral:
			switch pat.Lit {
			case "true":
				value = 1
			case "false", "()":
				value = 0
			default:
				n, err := strconv.ParseInt(pat.Lit, 0, 64)
				if err != nil {
					return fmt.Errorf("backend: invalid match literal %q", pat.Lit)
				}
				value = uint64(n)
			}
		case core.PatInr:
			value = 1
		}
		ok := b.addBlock("lit_ok")
		b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: v, B: immValue(value), Then: ok, Else: fail}
		b.curIdx = b.blockIdx[ok]
		return nil
	case core.PatCtor:
		if b.data.byCtor[pat.Name] == nil {
			return fmt.Errorf("backend: unknown constructor %s", pat.Name)
		}
		b.testCtor(pat.Name, v, fail)
		for i, sub := range pat.Args {
			if sub.Kind == core.PatWildcard {
				continue
			}
			if err := b.matchPattern(sub, b.field(pat.Name, v, i), fail); err != nil {
				return err
			}
		}
		return nil
	}
	return fmt.Errorf("backend: unsupported match pattern %d", pat.Kind)
}
