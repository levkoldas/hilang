package backend

import (
	"encoding/binary"
	"fmt"
	"hash/fnv"
)

// Profile-guided optimization by instrumentation (the counter scheme of
// gcc -fprofile-generate / -fprofile-use, per block rather than per spanning
// tree edge for simplicity).
//
// An instrumented build counts every execution of every block of the
// module as Build made it, before any optimization, and writes the counts
// to hilang.profile in the working directory whenever the program exits. A
// build using a profile checks that the profile belongs to the same
// program (a digest of the built module's shape) and then marks blocks
// that never ran cold and blocks that ran often hot: cold blocks are laid
// out away from the hot path and inlined into only when tiny, hot call
// sites are inlined more aggressively, and both weigh register allocation.
//
// The counters live at the arena base, which a reserved register holds
// (R13, x26, s9; global 2 on Wasm): the file name, then magic, digest and
// counter count, then one word per block.

// Profiling selects profile-guided compilation.
type Profiling struct {
	Instrument bool   // count block executions and write hilang.profile at exit
	Counts     []byte // a profile an instrumented build wrote
}

const (
	profileFile   = "hilang.profile"
	profileMagic  = 0x3150_4c49_48 // "HILP1"
	profileHeader = 5              // words: file name (2), magic, digest, count
	// A block is hot when it ran at least 1/profileHotShare as often as the
	// most executed block.
	profileHotShare = 16
)

// profileDigest identifies the module's shape as Build made it: function
// names, block labels and instruction counts.
func profileDigest(m *Module) uint64 {
	h := fnv.New64a()
	var word [8]byte
	for _, fn := range m.Functions {
		h.Write([]byte(fn.Name))
		for _, b := range fn.Blocks {
			h.Write([]byte(b.Label))
			binary.LittleEndian.PutUint64(word[:], uint64(len(b.Insts)))
			h.Write(word[:])
		}
	}
	return h.Sum64()
}

func profileBlocks(m *Module) int {
	n := 0
	for _, fn := range m.Functions {
		n += len(fn.Blocks)
	}
	return n
}

// instrument adds the block counters and the exit-time write.
func instrument(m *Module) {
	digest := profileDigest(m)
	n := profileBlocks(m)
	m.Heap = true
	m.profileBytes = 8 * (profileHeader + n)
	var name [16]byte
	copy(name[:], profileFile)
	counter := 0
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		next := maxVReg(fn) + 1
		reg := func() Value {
			v := Value{Kind: VReg, ID: next}
			next++
			return v
		}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			slot := immediate(uint64(profileHeader + counter))
			counter++
			base, old, inc := reg(), reg(), reg()
			count := []Inst{
				{Op: OpProfileBase, Dst: base},
				{Op: OpLoad, Dst: old, A: base, B: slot},
				{Op: OpAdd, Dst: inc, A: old, B: immediate(1)},
				{Op: OpStore, A: base, B: slot, C: inc},
			}
			if fn.Name == m.Entry && bi == 0 {
				count = append(count,
					Inst{Op: OpStore, A: base, B: immediate(0), C: immediate(binary.LittleEndian.Uint64(name[:8]))},
					Inst{Op: OpStore, A: base, B: immediate(1), C: immediate(binary.LittleEndian.Uint64(name[8:]))},
					Inst{Op: OpStore, A: base, B: immediate(2), C: immediate(profileMagic)},
					Inst{Op: OpStore, A: base, B: immediate(3), C: immediate(digest)},
					Inst{Op: OpStore, A: base, B: immediate(4), C: immediate(uint64(n))})
			}
			// After the phis and, in the entry block, the parameter loads.
			k := phiCount(b)
			for k < len(b.Insts) && b.Insts[k].Op == OpLoadParam {
				k++
			}
			b.Insts = append(append(append([]Inst(nil), b.Insts[:k]...), count...), b.Insts[k:]...)
			if b.Term.Kind == TermExit {
				p, fd, data := reg(), reg(), reg()
				b.Insts = append(b.Insts,
					Inst{Op: OpProfileBase, Dst: p},
					Inst{Op: OpSys, Dst: fd, Target: sysCreate, Args: []Value{p, immediate(uint64(len(profileFile)))}},
					Inst{Op: OpAdd, Dst: data, A: p, B: immediate(16)},
					Inst{Op: OpSys, Target: sysWrite, Args: []Value{fd, data, immediate(uint64(8 * (profileHeader - 2 + n)))}},
					Inst{Op: OpSys, Target: sysClose, Args: []Value{fd}})
			}
		}
	}
}

// applyProfile marks blocks cold or hot from a profile of this module and
// reports how many of each.
func applyProfile(m *Module, data []byte) (cold, hot int, err error) {
	n := profileBlocks(m)
	if len(data) != 8*(profileHeader-2+n) {
		return 0, 0, fmt.Errorf("backend: profile has %d bytes, this program needs %d", len(data), 8*(profileHeader-2+n))
	}
	word := func(i int) uint64 { return binary.LittleEndian.Uint64(data[8*i:]) }
	if word(0) != profileMagic || word(1) != profileDigest(m) || word(2) != uint64(n) {
		return 0, 0, fmt.Errorf("backend: the profile belongs to another program")
	}
	counts := make([]uint64, n)
	var peak uint64
	for i := range counts {
		counts[i] = word(3 + i)
		peak = max(peak, counts[i])
	}
	i := 0
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		entered := counts[i] > 0
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			switch c := counts[i]; {
			case entered && c == 0:
				if !b.Cold {
					b.Cold = true
					cold++
				}
			case peak > 0 && c >= peak/profileHotShare:
				b.Hot = true
				hot++
			}
			i++
		}
	}
	return cold, hot, nil
}
