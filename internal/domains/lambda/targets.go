package lambda

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"slices"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// Emit compiles the module for a virtual target with the native backend,
// twice, and requires both images to be byte-identical (the build is
// deterministic); it returns the image: the Wasm module, or the eBPF
// instructions. The optimization changes the backend refused building
// the image are noted on v (domains.View.NoteRefused).
func Emit(v *domains.View, target backend.Target) ([]byte, error) {
	md := v.Data
	var images [2][]byte
	refused := 0
	for i := range images {
		store, err := query.NewStore("")
		if err != nil {
			return nil, err
		}
		engine := query.NewEngine(store)
		backend.RegisterQueries(engine)
		obj, rep, err := backend.Emit(*md, hash.Bytes(core.Encode(*md)), backend.Options{Target: target, Opt: 2}, engine)
		if err != nil {
			return nil, err
		}
		images[i], refused = obj.Text, rep.ChangesRefused
	}
	if !bytes.Equal(images[0], images[1]) {
		return nil, fmt.Errorf("lambda: two %s builds of the module differ", target)
	}
	v.NoteRefused(refused)
	return images[0], nil
}

// WasmReport describes a validated Wasm module.
type WasmReport struct {
	Bytes     int      `json:"bytes"`
	Functions int      `json:"functions"`
	Types     int      `json:"types"`
	Imports   []string `json:"imports"`
	Exports   []string `json:"exports"`
	Memories  int      `json:"memories"`
	Digest    string   `json:"digest"`
}

// wasm section order (custom sections, id 0, may appear anywhere).
var wasmOrder = []byte{1, 2, 3, 4, 5, 13, 6, 7, 8, 9, 12, 10, 11}

// ValidateWasm checks a module against the core Wasm binary format and
// the HILANG Wasm contract (§20.2): sections in order and in bounds, every
// type a function type over numeric, vector or opaque reference types —
// no GC heap types (struct, array, recursive groups, typed or GC
// references), so no GC object can be created — exactly one linear memory
// (defined or imported), and one body per declared function.
func ValidateWasm(mod []byte) (WasmReport, error) {
	r := WasmReport{Bytes: len(mod), Digest: hash.Bytes(mod).String(), Imports: []string{}, Exports: []string{}}
	if len(mod) < 8 || !bytes.Equal(mod[:8], []byte{0, 'a', 's', 'm', 1, 0, 0, 0}) {
		return r, fmt.Errorf("wasm: not a version-1 module")
	}
	pos := 8
	last := -1
	codeBodies := -1
	for pos < len(mod) {
		id := mod[pos]
		pos++
		size, err := uleb(mod, &pos)
		if err != nil {
			return r, err
		}
		if pos+int(size) > len(mod) || int(size) < 0 {
			return r, fmt.Errorf("wasm: section %d overruns the module", id)
		}
		sec := mod[pos : pos+int(size)]
		pos += int(size)
		if id != 0 {
			k := slices.Index(wasmOrder, id)
			if k < 0 {
				return r, fmt.Errorf("wasm: unknown section %d", id)
			}
			if k <= last {
				return r, fmt.Errorf("wasm: section %d out of order", id)
			}
			last = k
		}
		p := 0
		switch id {
		case 1:
			n, err := uleb(sec, &p)
			if err != nil {
				return r, err
			}
			for range n {
				if p >= len(sec) || sec[p] != 0x60 {
					return r, fmt.Errorf("wasm: type %d is not a function type (a GC heap type is not allowed)", r.Types)
				}
				p++
				for range 2 {
					k, err := uleb(sec, &p)
					if err != nil {
						return r, err
					}
					for range k {
						if p >= len(sec) {
							return r, fmt.Errorf("wasm: truncated type section")
						}
						switch sec[p] {
						case 0x7F, 0x7E, 0x7D, 0x7C, 0x7B, 0x70, 0x6F:
						default:
							return r, fmt.Errorf("wasm: value type %#x in type %d is a GC reference", sec[p], r.Types)
						}
						p++
					}
				}
				r.Types++
			}
		case 2:
			n, err := uleb(sec, &p)
			if err != nil {
				return r, err
			}
			for range n {
				m, err := name(sec, &p)
				if err != nil {
					return r, err
				}
				f, err := name(sec, &p)
				if err != nil {
					return r, err
				}
				if p >= len(sec) {
					return r, fmt.Errorf("wasm: truncated import")
				}
				kind := sec[p]
				p++
				switch kind {
				case 0:
					if _, err := uleb(sec, &p); err != nil {
						return r, err
					}
				case 2:
					r.Memories++
					if err := limits(sec, &p); err != nil {
						return r, err
					}
				default:
					return r, fmt.Errorf("wasm: import %s.%s of kind %d (only functions and the memory are imported)", m, f, kind)
				}
				r.Imports = append(r.Imports, m+"."+f)
			}
		case 3:
			n, err := uleb(sec, &p)
			if err != nil {
				return r, err
			}
			r.Functions = int(n)
		case 5:
			n, err := uleb(sec, &p)
			if err != nil {
				return r, err
			}
			r.Memories += int(n)
		case 7:
			n, err := uleb(sec, &p)
			if err != nil {
				return r, err
			}
			for range n {
				e, err := name(sec, &p)
				if err != nil {
					return r, err
				}
				p++
				if _, err := uleb(sec, &p); err != nil {
					return r, err
				}
				r.Exports = append(r.Exports, e)
			}
		case 10:
			n, err := uleb(sec, &p)
			if err != nil {
				return r, err
			}
			codeBodies = int(n)
			for range n {
				size, err := uleb(sec, &p)
				if err != nil {
					return r, err
				}
				if p+int(size) > len(sec) {
					return r, fmt.Errorf("wasm: function body overruns the code section")
				}
				p += int(size)
			}
		}
	}
	if r.Memories != 1 {
		return r, fmt.Errorf("wasm: the module has %d linear memories, the contract one", r.Memories)
	}
	if max(codeBodies, 0) != r.Functions {
		return r, fmt.Errorf("wasm: %d function declarations, %d bodies", r.Functions, codeBodies)
	}
	return r, nil
}

func uleb(b []byte, p *int) (uint64, error) {
	var x uint64
	for shift := 0; shift < 64; shift += 7 {
		if *p >= len(b) {
			return 0, fmt.Errorf("wasm: truncated LEB128")
		}
		c := b[*p]
		*p++
		x |= uint64(c&0x7f) << shift
		if c&0x80 == 0 {
			return x, nil
		}
	}
	return 0, fmt.Errorf("wasm: LEB128 too long")
}

func name(b []byte, p *int) (string, error) {
	n, err := uleb(b, p)
	if err != nil {
		return "", err
	}
	if *p+int(n) > len(b) {
		return "", fmt.Errorf("wasm: truncated name")
	}
	s := string(b[*p : *p+int(n)])
	*p += int(n)
	return s, nil
}

func limits(b []byte, p *int) error {
	if *p >= len(b) {
		return fmt.Errorf("wasm: truncated limits")
	}
	flags := b[*p]
	*p++
	if _, err := uleb(b, p); err != nil {
		return err
	}
	if flags&1 != 0 {
		if _, err := uleb(b, p); err != nil {
			return err
		}
	}
	return nil
}

// BPFReport describes a verified eBPF program.
type BPFReport struct {
	Instructions int    `json:"instructions"`
	BackEdges    int    `json:"back_edges"`
	Calls        int    `json:"calls"`
	StackBytes   int    `json:"stack_bytes"`
	Digest       string `json:"digest"`
}

type bpfInsn struct {
	op       byte
	dst, src byte
	off      int16
	imm      int32
}

const bpfMaxInsns = 1_000_000

// ValidateBPF performs the kernel verifier's structural and data-flow
// checks on an eBPF program: every opcode is defined and every register
// number valid; r10 (the frame pointer) is never written; every jump and
// bpf-to-bpf call lands on an instruction start inside the program; along
// every path each register is written before it is read (r1 and r10 are
// live at entry, a call defines r0 and clobbers r1–r5), r0 is set at every
// exit; and stack accesses through r10 stay within its 512 bytes. Loops
// are allowed (back edges are reported): HILANG code is total, so every loop
// is bounded.
func ValidateBPF(text []byte) (BPFReport, error) {
	r := BPFReport{Digest: hash.Bytes(text).String()}
	if len(text) == 0 || len(text)%8 != 0 {
		return r, fmt.Errorf("ebpf: the program is %d bytes, not a whole number of instructions", len(text))
	}
	n := len(text) / 8
	if n > bpfMaxInsns {
		return r, fmt.Errorf("ebpf: %d instructions exceed the verifier's %d", n, bpfMaxInsns)
	}
	r.Instructions = n
	insns := make([]bpfInsn, n)
	second := make([]bool, n) // the second slot of a 64-bit immediate load
	for i := range insns {
		b := text[8*i:]
		insns[i] = bpfInsn{op: b[0], dst: b[1] & 0xf, src: b[1] >> 4, off: int16(binary.LittleEndian.Uint16(b[2:])), imm: int32(binary.LittleEndian.Uint32(b[4:]))}
		if second[i] {
			continue
		}
		if insns[i].op == 0x18 {
			if i+1 >= n {
				return r, fmt.Errorf("ebpf: truncated 64-bit load at %d", i)
			}
			second[i+1] = true
		}
	}
	type succ struct{ to []int }
	next := make([]succ, n)
	for i, in := range insns {
		if second[i] {
			continue
		}
		if in.dst > 10 || in.src > 10 {
			return r, fmt.Errorf("ebpf: register out of range at %d", i)
		}
		class := in.op & 7
		target := func(off int) (int, error) {
			t := i + 1 + off
			if t < 0 || t >= n || second[t] {
				return 0, fmt.Errorf("ebpf: jump at %d lands outside the program or inside an instruction", i)
			}
			if t <= i {
				r.BackEdges++
			}
			return t, nil
		}
		fall := i + 1
		if in.op == 0x18 {
			fall = i + 2
		}
		switch {
		case in.op == 0x95: // exit
		case in.op == 0x85: // call
			r.Calls++
			if in.src == 1 {
				if _, err := target(int(in.imm)); err != nil {
					return r, err
				}
			}
			next[i].to = []int{fall}
		case class == 5 || class == 6:
			t, err := target(int(in.off))
			if err != nil {
				return r, err
			}
			if in.op&0xf0 == 0x00 && class == 5 { // ja
				next[i].to = []int{t}
			} else {
				next[i].to = []int{fall, t}
			}
		default:
			if fall >= n {
				return r, fmt.Errorf("ebpf: execution falls off the end after %d", i)
			}
			next[i].to = []int{fall}
		}
	}
	// Initialized registers: a bit set per instruction, intersected at
	// joins, to a fixpoint (loops included).
	const all = uint16(1<<11 - 1)
	in := make([]uint16, n)
	for i := range in {
		in[i] = all
	}
	in[0] = 1<<1 | 1<<10
	reached := make([]bool, n)
	reached[0] = true
	work := []int{0}
	minStack := 0
	for len(work) > 0 {
		i := work[len(work)-1]
		work = work[:len(work)-1]
		ins := insns[i]
		set := in[i]
		need := func(reg byte) error {
			if set&(1<<reg) == 0 {
				return fmt.Errorf("ebpf: r%d is read before it is written at %d", reg, i)
			}
			return nil
		}
		write := func(reg byte) error {
			if reg == 10 {
				return fmt.Errorf("ebpf: the frame pointer r10 is written at %d", i)
			}
			set |= 1 << reg
			return nil
		}
		class := ins.op & 7
		var err error
		switch {
		case ins.op == 0x95:
			err = need(0)
		case ins.op == 0x85:
			set &^= 0b111110
			set |= 1
		case ins.op == 0x18:
			err = write(ins.dst)
		case class == 4 || class == 7: // ALU, ALU64
			if ins.op&0xf0 != 0xb0 { // every operation but mov reads its destination
				err = need(ins.dst)
			}
			if err == nil && ins.op&0x08 != 0 && ins.op&0xf0 != 0x80 && ins.op&0xf0 != 0xd0 { // a register source (neg and byte swaps have none)
				err = need(ins.src)
			}
			if err == nil {
				err = write(ins.dst)
			}
		case class == 1: // LDX
			if err = need(ins.src); err == nil {
				if ins.src == 10 {
					minStack = min(minStack, int(ins.off))
					if ins.off >= 0 || ins.off < -512 {
						err = fmt.Errorf("ebpf: stack load at offset %d at %d", ins.off, i)
					}
				}
				if err == nil {
					err = write(ins.dst)
				}
			}
		case class == 2 || class == 3: // ST, STX
			if err = need(ins.dst); err == nil && class == 3 {
				err = need(ins.src)
			}
			if err == nil && ins.dst == 10 {
				minStack = min(minStack, int(ins.off))
				if ins.off >= 0 || ins.off < -512 {
					err = fmt.Errorf("ebpf: stack store at offset %d at %d", ins.off, i)
				}
			}
		case class == 5 || class == 6:
			if ins.op&0xf0 != 0x00 || class == 6 {
				if err = need(ins.dst); err == nil && ins.op&0x08 != 0 {
					err = need(ins.src)
				}
			}
		default:
			err = fmt.Errorf("ebpf: undefined opcode %#x at %d", ins.op, i)
		}
		if err != nil {
			return r, err
		}
		for _, t := range next[i].to {
			merged := set
			if reached[t] {
				merged &= in[t]
			}
			if !reached[t] || merged != in[t] {
				reached[t] = true
				in[t] = merged
				work = append(work, t)
			}
		}
	}
	r.StackBytes = -minStack
	return r, nil
}
