package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
)

// Wasm indirect calls. A function's code address is its slot in the
// module's one funcref table, which holds exactly the address-taken
// functions (the OpFuncAddr targets) in function order, so OpFuncAddr is
// a constant (wasmResolveData); OpCallIndirect is call_indirect through
// that table with the type (n i64) -> i64 of its signature's arity, and
// a slot holding a function of another type, or no slot, traps (the
// engine checks every indirect call's type).

// wasmTableSlots is the slot of each address-taken function of funcs.
func wasmTableSlots(funcs []Function) map[string]uint32 {
	taken := map[string]bool{}
	for fi := range funcs {
		for _, b := range funcs[fi].Blocks {
			for _, inst := range b.Insts {
				if inst.Op == OpFuncAddr {
					taken[inst.Target] = true
				}
			}
		}
	}
	slots := make(map[string]uint32, len(taken))
	for _, fn := range funcs {
		if taken[fn.Name] {
			slots[fn.Name] = uint32(len(slots))
		}
	}
	return slots
}

// wasmTable is the funcref table of the module whose MIR is funcs (before
// wasmResolveData): the function index of each slot, and the arity of
// every indirect call's signature.
func wasmTable(funcs []Function, indices map[string]uint32) (elems []uint32, arities []int, err error) {
	slots := wasmTableSlots(funcs)
	elems = make([]uint32, len(slots))
	for name, slot := range slots {
		elems[slot] = indices[name]
	}
	for fi := range funcs {
		for _, b := range funcs[fi].Blocks {
			for _, inst := range b.Insts {
				if inst.Op != OpCallIndirect {
					continue
				}
				sig, err := parseSig(inst.Target)
				if err != nil {
					return nil, nil, fmt.Errorf("backend: wasm: %s: %w", funcs[fi].Name, err)
				}
				if !slices.Contains(arities, len(sig.Params)) {
					arities = append(arities, len(sig.Params))
				}
			}
		}
	}
	return elems, arities, nil
}

// wasmTableSections are the table section (one funcref table of exactly
// the elements) and the element section filling it from slot 0, or nil
// when the module takes no address and calls nothing indirectly.
func wasmTableSections(elems []uint32, indirect bool) (table, elem []byte) {
	if len(elems) == 0 && !indirect {
		return nil, nil
	}
	table = []byte{1, 0x70, 0x01} // one funcref table, limits min = max
	table = binary.AppendUvarint(table, uint64(len(elems)))
	table = binary.AppendUvarint(table, uint64(len(elems)))
	elem = []byte{1, 0x00, 0x41, 0x00, 0x0b} // active, table 0, offset i32.const 0
	elem = binary.AppendUvarint(elem, uint64(len(elems)))
	for _, f := range elems {
		elem = binary.AppendUvarint(elem, uint64(f))
	}
	return table, elem
}

// callIndirect emits an OpCallIndirect: the arguments, then the code
// address wrapped to the table's i32 index, then call_indirect.
func (e *wasmEncoder) callIndirect(inst Inst) error {
	typ, err := e.indirectType(inst)
	if err != nil {
		return err
	}
	for _, arg := range inst.Args {
		if err := e.push(arg); err != nil {
			return err
		}
	}
	if err := e.push(inst.A); err != nil {
		return err
	}
	e.emit(0xa7, 0x11) // i32.wrap_i64; call_indirect
	e.uleb(uint64(typ))
	e.emit(0x00) // table 0
	return e.localSet(inst.Dst)
}

// indirectType is the Wasm type index of OpCallIndirect inst's signature.
func (e *wasmEncoder) indirectType(inst Inst) (uint32, error) {
	sig, err := parseSig(inst.Target)
	if err != nil {
		return 0, err
	}
	if len(sig.Params) != len(inst.Args) {
		return 0, fmt.Errorf("indirect call %q with %d arguments", inst.Target, len(inst.Args))
	}
	typ, ok := e.types[len(sig.Params)]
	if !ok {
		return 0, fmt.Errorf("indirect call %q has no Wasm type", inst.Target)
	}
	return typ, nil
}
