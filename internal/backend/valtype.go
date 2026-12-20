package backend

import "fmt"

// valType is the inferred kind of a 64-bit word. The lattice is
// tyNone < {tyInt, tyPtr, tyF64} < tyWord: tyNone is "no value yet",
// tyWord "may be any of them".
type valType uint8

const (
	tyNone valType = iota
	tyInt
	tyPtr
	tyF64
	tyWord
)

var valTypeNames = [...]string{tyNone: "none", tyInt: "int", tyPtr: "ptr", tyF64: "f64", tyWord: "word"}

func (t valType) String() string { return valTypeNames[t] }

func joinType(a, b valType) valType {
	switch {
	case a == tyNone:
		return b
	case b == tyNone, a == b:
		return a
	}
	return tyWord
}

// resultType is the type inst produces given the types of its operands.
func resultType(inst *Inst, typeOf func(Value) valType) valType {
	switch op := inst.Op; {
	case op == OpAlloc, op == OpRegionEnter, op == OpHeapMark, op == OpProfileBase, op == OpDataAddr, op == OpFrameAddr:
		return tyPtr
	case op == OpAdd || op == OpSub:
		a, b := typeOf(inst.A), typeOf(inst.B)
		switch {
		case a == tyPtr && b == tyInt, a == tyInt && b == tyPtr && op == OpAdd:
			return tyPtr // address arithmetic
		case a == tyInt && b == tyInt:
			return tyInt
		}
		return tyWord
	case op == OpMov:
		return typeOf(inst.A)
	case op == OpSelect:
		return joinType(typeOf(inst.C), typeOf(inst.D))
	case op == OpPhi:
		t := tyNone
		for _, arg := range inst.Phi {
			t = joinType(t, typeOf(arg.Value))
		}
		return t
	case op >= OpFAdd && op <= OpFSqrt, op == OpIntToFloat:
		return tyF64
	case isSetOp(op), op >= OpFEq && op <= OpFLe, op == OpFloatToInt,
		op == OpPopcnt, op == OpClz, op == OpCtz, op == OpLoadByte, op == OpMMIORead:
		return tyInt
	}
	return tyWord
}

// typeError reports a definite type conflict of inst: a pointer used as a
// float, a float used as an address, or a region exit of a non-pointer.
// tyWord never conflicts. name renders an operand for the message.
func typeError(inst *Inst, typeOf func(Value) valType, name func(Value) string) error {
	if isFloatOp(inst.Op) {
		for _, v := range [...]Value{inst.A, inst.B} {
			if typeOf(v) == tyPtr {
				return fmt.Errorf("pointer %s used as a float", name(v))
			}
		}
	}
	switch inst.Op {
	case OpLoad, OpStore, OpLoadByte, OpStoreByte, OpFreeTop, OpMMIORead, OpMMIOWrite, OpCallIndirect:
		if typeOf(inst.A) == tyF64 {
			return fmt.Errorf("float %s used as an address", name(inst.A))
		}
	case OpRegionExit:
		if t := typeOf(inst.A); t != tyPtr {
			return fmt.Errorf("region exit of %s %s", t, name(inst.A))
		}
	}
	return nil
}

// inferTypes computes the type of every virtual register of fn in SSA
// form: a sparse fixpoint over def-use chains (phis may be cyclic). Each
// register rises at most twice, and only users of changed registers are
// rescheduled. The packed use lists take O(register slots + uses) space.
func inferTypes(fn *Function) []valType {
	types := make([]valType, maxVReg(fn)+1)
	insts := make([]*Inst, 0, instCount(fn))
	offsets := make([]int, len(types)+1)
	count := func(v *Value) {
		if v.Kind == VReg {
			offsets[v.ID]++
		}
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Dst.Kind == VReg {
				insts = append(insts, inst)
				forEachUse(inst, count)
			}
		}
	}
	if len(insts) == 0 {
		return types
	}
	// Prefix sums give the ends of packed use lists. Fill backwards so
	// the lists retain instruction order and offsets become row starts.
	total := 0
	for i, n := range offsets {
		total += n
		offsets[i] = total
	}
	users := make([]int32, total)
	for i := len(insts) - 1; i >= 0; i-- {
		forEachUse(insts[i], func(v *Value) {
			if v.Kind == VReg {
				offsets[v.ID]--
				users[offsets[v.ID]] = int32(i)
			}
		})
	}
	typeOf := func(v Value) valType {
		switch v.Kind {
		case VReg:
			return types[v.ID]
		case Immediate:
			return tyInt
		}
		return tyWord
	}
	// Seed in text order, but drain pending users first, in LIFO order.
	// In particular, arithmetic with not-yet-typed inputs can widen to
	// tyWord, so reordering evaluations can change the inferred types.
	// A seed already evaluated through a use adds no new information.
	var inline [32]int32
	work := inline[:0]
	evaluated := make([]bool, len(insts))
	for next := 0; next < len(insts) || len(work) != 0; {
		var i int
		if len(work) != 0 {
			i = int(work[len(work)-1])
			work = work[:len(work)-1]
			evaluated[i] = true
		} else {
			i = next
			next++
			if evaluated[i] {
				continue
			}
		}
		inst := insts[i]
		d := inst.Dst.ID
		if t := joinType(types[d], resultType(inst, typeOf)); t != types[d] {
			types[d] = t
			work = append(work, users[offsets[d]:offsets[d+1]]...)
		}
	}
	return types
}

// verifyTypes reports the first definite type conflict in fn.
func verifyTypes(fn *Function) error {
	// Only instructions that check a virtual operand need the analysis.
	var types []valType
	typeOf := func(v Value) valType {
		switch v.Kind {
		case VReg:
			if types == nil {
				types = inferTypes(fn)
			}
			return types[v.ID]
		case Immediate:
			return tyInt
		}
		return tyWord
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			if err := typeError(&b.Insts[ii], typeOf, Value.String); err != nil {
				return fmt.Errorf("backend: types: %s/%s: %v", fn.Name, b.Label, err)
			}
		}
	}
	return nil
}
