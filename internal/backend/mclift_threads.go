package backend

import (
	"encoding/binary"
	"fmt"
	"sync"
)

// Spawn and join on AArch64 and RISC-V (concurrency.go), lifted as axioms
// like the other runtime sequences: the lifter re-encodes each sequence
// with the task already in the encoder's task register (x9, t3) and
// matches the function's words against it exactly, local branches
// included. The one word that differs per use is the child's call of
// the spawned function, matched as a call of a known function whose
// name becomes the lifted OpSpawn's target. With C code linked, spawn
// also builds the child's TLS area (threadArea); its addresses of the
// linker's __hi_tls_* symbols are matched as the address pair (adrp +
// add, auipc + addi) with the relocation naming the expected symbol.
// Every caller-saved register is clobbered afterwards, as the MIR
// operation's clobbers state.

// liftThreadCallee is the placeholder callee of the reference spawn.
const liftThreadCallee = "\x00spawned"

// threadSequence is a reference spawn or join: its words, the index of
// the child's call (-1 for join) and the symbol of each address pair by
// the index of its first word.
type threadSequence struct {
	words []uint32
	call  int
	data  map[int]string
}

var armThreadSequences = sync.OnceValue(func() []threadSequence {
	words := func(areas bool, emit func(e *armEncoder) error) threadSequence {
		e := &armEncoder{labels: map[string]int{}, heap: true, threadAreas: areas}
		if err := emit(e); err != nil {
			panic(fmt.Sprintf("backend: reference thread sequence: %v", err))
		}
		out := make([]byte, 0, 4*len(e.code))
		for _, w := range e.code {
			out = appendWordLE(out, w)
		}
		seq := threadSequence{call: -1, data: map[int]string{}}
		for _, p := range e.patches {
			switch {
			case p.target == liftThreadCallee:
				seq.call = p.at
				continue
			case p.kind == armPatchDataPage:
				seq.data[p.at] = p.target
				continue
			case p.kind == armPatchDataLo12:
				continue
			}
			label, ok := e.labels[p.target]
			if !ok {
				panic("backend: reference thread sequence: unresolved label " + p.target)
			}
			if err := patchArm64Word(out, 4*p.at, 4*label, p.kind); err != nil {
				panic(fmt.Sprintf("backend: reference thread sequence: %v", err))
			}
		}
		seq.words = make([]uint32, len(e.code))
		for i := range seq.words {
			seq.words[i] = binary.LittleEndian.Uint32(out[4*i:])
		}
		return seq
	}
	spawn := func(areas bool) threadSequence {
		return words(areas, func(e *armEncoder) error {
			return e.spawn(Inst{Op: OpSpawn, Target: liftThreadCallee, Args: []Value{regValue(armX9)}})
		})
	}
	join := words(false, func(e *armEncoder) error {
		return e.join(Inst{Op: OpJoin, Dst: regValue(armX16), Args: []Value{regValue(armX9)}}, armRegOperand(armX16))
	})
	return []threadSequence{spawn(false), spawn(true), join}
})

// matchThread recognizes spawn (on the task in x9) and join (of the task
// in x9 into x16) on AArch64.
func (l *armLifter) matchThread(insts []machineInst, i int) (int, []Inst) {
	if !l.fm.Heap {
		return 0, nil
	}
	for _, seq := range armThreadSequences() {
		m := &armMatch{insts: insts, at: i, ok: true}
		var callee *FuncMap
		for k := 0; k < len(seq.words); k++ {
			if sym, ok := seq.data[k]; ok {
				// adrp rd, sym; add rd, rd, :lo12:sym (immediates
				// left to the relocations).
				at := m.at
				m.masked(0x9f00001f, seq.words[k])
				m.masked(0xffc003ff, seq.words[k+1])
				if !m.ok || l.fm.Data[insts[at].at] != sym {
					m.ok = false
					break
				}
				k++
				continue
			}
			if k != seq.call {
				m.word(seq.words[k])
				continue
			}
			if !m.ok || m.at >= len(insts) || !insts[m.at].call || insts[m.at].builtin != nil {
				m.ok = false
				break
			}
			callee = l.byStart[insts[m.at].target]
			m.at++
		}
		if !m.ok {
			continue
		}
		if seq.call < 0 {
			return m.at - i, []Inst{{Op: OpJoin, Dst: regValue(armX16), Args: []Value{regValue(armX9)}}}
		}
		if callee == nil {
			return 0, nil
		}
		return m.at - i, []Inst{{Op: OpSpawn, Target: callee.Name, Args: []Value{regValue(armX9)}}}
	}
	return 0, nil
}

var riscvThreadSequences = sync.OnceValue(func() []threadSequence {
	words := func(areas bool, emit func(e *riscvEncoder) error) threadSequence {
		e := &riscvEncoder{labels: map[string]int{}, heap: true, threadAreas: areas}
		if err := emit(e); err != nil {
			panic(fmt.Sprintf("backend: reference thread sequence: %v", err))
		}
		seq := threadSequence{call: -1, data: map[int]string{}}
		for _, p := range e.patches {
			switch {
			case p.target == liftThreadCallee && p.kind == riscvPatchPCRel:
				seq.call = p.at / 4
			case p.kind == riscvPatchData:
				seq.data[p.at/4] = p.target
			default:
				panic("backend: reference thread sequence: unexpected patch " + p.target)
			}
		}
		seq.words = make([]uint32, len(e.code)/4)
		for i := range seq.words {
			seq.words[i] = binary.LittleEndian.Uint32(e.code[4*i:])
		}
		return seq
	}
	spawn := func(areas bool) threadSequence {
		return words(areas, func(e *riscvEncoder) error {
			return e.spawn(Inst{Op: OpSpawn, Target: liftThreadCallee, Args: []Value{regValue(riscvT3)}})
		})
	}
	join := words(false, func(e *riscvEncoder) error {
		// Without a destination; the result load into t0 follows.
		if err := e.join(Inst{Op: OpJoin, Args: []Value{regValue(riscvT3)}}); err != nil {
			return err
		}
		e.emitWord(riscvIType(8, riscvT3, riscvF3LD, riscvT0, riscvOpLoad))
		return nil
	})
	return []threadSequence{spawn(false), spawn(true), join}
})

// matchThread recognizes spawn (on the task in t3) and join (of the task
// in t3 into t0) on RISC-V. The child's call is auipc ra plus jalr ra.
func (l *riscvLifter) matchThread(insts []machineInst, i int) (int, *builtinInst) {
	if !l.fm.Heap {
		return 0, nil
	}
	for _, seq := range riscvThreadSequences() {
		m := &riscvMatch{insts: insts, at: i, ok: true}
		var callee *FuncMap
		for k := 0; k < len(seq.words); k++ {
			if sym, ok := seq.data[k]; ok {
				// auipc rd, sym; addi rd, rd, %pcrel_lo (immediates
				// left to the relocations).
				at := m.at
				if !m.ok || at+1 >= len(insts) || insts[at].builtin != nil || insts[at+1].builtin != nil ||
					insts[at].rv.Enc&0xfff != seq.words[k]&0xfff || insts[at+1].rv.Enc&0xfffff != seq.words[k+1]&0xfffff ||
					l.fm.Data[insts[at].at] != sym {
					m.ok = false
					break
				}
				m.at += 2
				k++
				continue
			}
			if k != seq.call {
				m.word(seq.words[k])
				continue
			}
			at := m.at
			if !m.ok || at+1 >= len(insts) || !insts[at].call || insts[at].builtin != nil || insts[at+1].builtin != nil ||
				insts[at].rv.Enc&0xfff != seq.words[k]&0xfff || insts[at+1].rv.Enc&0xfffff != seq.words[k+1]&0xfffff {
				m.ok = false
				break
			}
			callee = l.byStart[insts[at].target]
			m.at += 2
			k++
		}
		if !m.ok {
			continue
		}
		if seq.call < 0 {
			return m.at - i, &builtinInst{insts: []Inst{{Op: OpJoin, Dst: regValue(riscvT0), Args: []Value{regValue(riscvT3)}}}}
		}
		if callee == nil {
			return 0, nil
		}
		return m.at - i, &builtinInst{insts: []Inst{{Op: OpSpawn, Target: callee.Name, Args: []Value{regValue(riscvT3)}}}}
	}
	return 0, nil
}
