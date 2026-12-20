package backend

import "math/bits"

// Instruction scheduling (implementation.md §23.1): a list scheduler over
// each basic block of the out-of-SSA program, before register allocation.
// It orders the instructions by their critical path under the target's
// latency model, so a long-latency result (a multiply, a load, a divide,
// a floating-point operation) starts as early as its operands allow and
// the instructions that do not depend on it fill the wait. In-order cores
// (Cortex-A55, SiFive U74) gain the most; out-of-order cores see fewer
// dependency stalls at the window's edge.
//
// Constraints, so the reordered block computes exactly what it did:
//   - data dependences on registers: a definition precedes its uses (RAW);
//     after SSA destruction a register may be redefined, so a use precedes
//     the next definition (WAR) and definitions keep their order (WAW);
//   - every instruction that is not freely movable (vgEffect: stores,
//     calls, system calls, traps, checked arithmetic that may overflow)
//     keeps its order relative to every other such instruction;
//   - calls, system calls, threads and argument parsing are barriers: no
//     value moves across them, so scheduling never lengthens a lifetime
//     across a call (which would cost a callee-saved register or a spill);
//   - the entry block's parameter loads stay first.
//
// Register pressure: once the values defined and still awaiting uses
// reach the register file's size less a margin, the scheduler prefers the
// ready instruction that ends the most lifetimes, so scheduling does not
// cause spills. The pass is translation-validated by value graphs like
// every optimization; an unproved reordering is undone.

// latency is the result latency of op in cycles on target: a scheduling
// model of a typical core of the target (x86-64: Skylake/Zen; AArch64:
// Cortex-A76/Neoverse N1; RISC-V: SiFive U74), not an exact timing.
func latency(op Opcode, target Target) int {
	type lat struct{ x86, arm, rv int }
	var l lat
	switch op {
	case OpMul, OpMulChecked:
		l = lat{3, 3, 3}
	case OpMulHi, OpUMulHi:
		l = lat{4, 4, 5}
	case OpDiv, OpMod:
		l = lat{18, 12, 20}
	case OpLoad, OpLoadByte:
		l = lat{5, 4, 3}
	case OpFAdd, OpFSub:
		l = lat{4, 2, 4}
	case OpFMul:
		l = lat{4, 3, 4}
	case OpFDiv:
		l = lat{14, 12, 20}
	case OpFSqrt:
		l = lat{18, 15, 25}
	case OpIntToFloat, OpFloatToInt, OpFEq, OpFNe, OpFLt, OpFLe:
		l = lat{5, 3, 4}
	case OpPopcnt, OpClz, OpCtz:
		l = lat{3, 3, 2}
	default:
		return 1
	}
	switch target {
	case AArch64:
		return l.arm
	case RISCV64:
		return l.rv
	}
	return l.x86
}

// scheduleBarrier reports whether no instruction may move across inst.
func scheduleBarrier(inst *Inst) bool {
	switch inst.Op {
	case OpCall, OpCallIndirect, OpSys, OpSpawn, OpJoin, OpArgv, OpVector, OpFence, OpLoadParam, OpPhi,
		OpMMIORead, OpMMIOWrite: // device accesses keep their program order
		return true
	}
	return false
}

// scheduleModule schedules every function of m under translation
// validation; Wasm engines and the eBPF verifier schedule for themselves.
func scheduleModule(m *Module, rep *Report) error {
	switch m.Target {
	case WASM32, WASM64, BPF:
		return nil
	}
	rf := regFileOf(m)
	for i := range m.Functions {
		fn := &m.Functions[i]
		if _, err := runStage(stageSchedule, fn, m, rep, func() bool { return scheduleFunction(fn, m.Target, rf) }); err != nil {
			return err
		}
	}
	return nil
}

// scheduleFunction schedules every block of fn and reports whether any
// block changed.
func scheduleFunction(fn *Function, target Target, rf *regFile) bool {
	limit := scheduleLimit(rf)
	changed := false
	for bi := range fn.Blocks {
		forEachRegion(fn.Blocks[bi].Insts, func(region []Inst) {
			if scheduleRegion(region, target, limit) {
				changed = true
			}
		})
	}
	return changed
}

// scheduleLimit is the number of live values the scheduler keeps below the
// integer register file, with a margin for temporaries.
func scheduleLimit(rf *regFile) int {
	if rf.fpAvail != 0 {
		return bits.OnesCount64(rf.avail&^rf.fpAvail) - 4
	}
	return rf.count() - 4
}

// forEachRegion calls fn on every maximal barrier-free run of more than
// two instructions of a block: the regions the scheduler reorders.
func forEachRegion(insts []Inst, fn func([]Inst)) {
	start := 0
	for i := 0; i <= len(insts); i++ {
		if i == len(insts) || scheduleBarrier(&insts[i]) {
			if i-start > 2 {
				fn(insts[start:i])
			}
			start = i + 1
		}
	}
}

// scheduleRegion reorders insts (no barriers among them) in place and
// reports whether the order changed.
func scheduleRegion(insts []Inst, target Target, limit int) bool {
	succ, preds, ok := scheduleDeps(insts)
	if !ok {
		return false
	}
	order := listOrder(insts, succ, preds, target, limit)
	if len(order) != len(insts) {
		return false // a cycle cannot happen; keep the block as it is
	}
	moved := false
	for k, i := range order {
		if k != i {
			moved = true
			break
		}
	}
	if !moved {
		return false
	}
	out := make([]Inst, len(insts))
	for k, i := range order {
		out[k] = insts[i]
	}
	copy(insts, out)
	return true
}

// scheduleDeps is the dependence graph of a region: succ[i] are the
// instructions that must follow i, preds[i] how many must precede it. ok
// is false for code the scheduler leaves alone (spill slots appear only
// after allocation).
func scheduleDeps(insts []Inst) (succ [][]int32, preds []int, ok bool) {
	n := len(insts)
	succ = make([][]int32, n)
	preds = make([]int, n)
	edge := func(from, to int) {
		succ[from] = append(succ[from], int32(to))
		preds[to]++
	}
	lastDef := map[int]int{}     // register → last definition so far
	usesSince := map[int][]int{} // register → uses since its last definition
	lastEffect := -1
	reg := func(v Value) (int, bool) { return v.ID, v.Kind == VReg }
	for i := range insts {
		inst := &insts[i]
		seen := map[int]bool{}
		forEachUse(inst, func(v *Value) {
			r, ok := reg(*v)
			if !ok || seen[r] {
				return
			}
			seen[r] = true
			if d, ok := lastDef[r]; ok {
				edge(d, i) // RAW
			}
			usesSince[r] = append(usesSince[r], i)
		})
		if inst.Dst.Kind == StackSlot {
			return nil, nil, false
		}
		if r, ok := reg(inst.Dst); ok {
			for _, u := range usesSince[r] {
				if u != i {
					edge(u, i) // WAR
				}
			}
			if d, ok := lastDef[r]; ok {
				edge(d, i) // WAW
			}
			lastDef[r], usesSince[r] = i, nil
		}
		if vgEffect(inst) {
			if lastEffect >= 0 {
				edge(lastEffect, i)
			}
			lastEffect = i
		}
	}
	return succ, preds, true
}

// listOrder is the list scheduler's order of a region: by critical path
// under the target's latencies, the ready instructions first, preferring
// the instruction that ends the most lifetimes once limit values are
// live. preds is consumed.
func listOrder(insts []Inst, succ [][]int32, preds []int, target Target, limit int) []int {
	n := len(insts)
	// Height: the longest latency path from an instruction to the end.
	height := make([]int, n)
	for i := n - 1; i >= 0; i-- {
		h := 0
		for _, s := range succ[i] {
			h = max(h, height[s])
		}
		height[i] = h + latency(insts[i].Op, target)
	}
	// Remaining uses per register defined in the region, for pressure.
	remaining := map[int]int{}
	for i := range insts {
		forEachUse(&insts[i], func(v *Value) {
			if v.Kind == VReg {
				remaining[v.ID]++
			}
		})
	}
	live := 0
	ready := make([]int, 0, n)
	earliest := make([]int, n)
	for i := range n {
		if preds[i] == 0 {
			ready = append(ready, i)
		}
	}
	order := make([]int, 0, n)
	cycle := 0
	for len(ready) > 0 {
		best := -1
		pressured := live >= limit
		kills := func(i int) int {
			k := 0
			forEachUse(&insts[i], func(v *Value) {
				if v.Kind == VReg && remaining[v.ID] == 1 {
					k++
				}
			})
			if insts[i].Dst.Kind == VReg {
				k--
			}
			return k
		}
		better := func(i, j int) bool { // is i a better choice than j?
			ai, aj := earliest[i] <= cycle, earliest[j] <= cycle
			if pressured {
				if ki, kj := kills(i), kills(j); ki != kj {
					return ki > kj
				}
			}
			if ai != aj {
				return ai
			}
			if height[i] != height[j] {
				return height[i] > height[j]
			}
			return i < j
		}
		for k, i := range ready {
			if best < 0 || better(i, ready[best]) {
				best = k
			}
		}
		i := ready[best]
		ready = append(ready[:best], ready[best+1:]...)
		cycle = max(cycle, earliest[i]) + 1
		order = append(order, i)
		forEachUse(&insts[i], func(v *Value) {
			if v.Kind == VReg {
				remaining[v.ID]--
				if remaining[v.ID] == 0 {
					live--
				}
			}
		})
		if insts[i].Dst.Kind == VReg && remaining[insts[i].Dst.ID] > 0 {
			live++
		}
		done := max(cycle-1, earliest[i]) + latency(insts[i].Op, target)
		for _, s := range succ[i] {
			earliest[s] = max(earliest[s], done)
			preds[s]--
			if preds[s] == 0 {
				ready = append(ready, int(s))
			}
		}
	}
	return order
}
