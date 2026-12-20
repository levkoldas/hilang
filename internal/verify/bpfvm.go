package verify

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/backend"
)

// The eBPF model: a static verifier with the Linux verifier's structural
// rules (verifyBPF) and a VM that executes a loaded object (bpfload.go)
// while it checks, on the path it runs, the verifier's data-flow rules:
// every register carries the verifier's type (scalar, context, stack,
// packet, packet end, map, map value, map value or null), pointers move
// only by the arithmetic the verifier admits, memory is read and written
// only through pointers in bounds (the stack only where initialized, the
// packet only below an end a comparison with data_end proved, a map
// value only after its lookup's result was compared with null), and
// helper calls take arguments of the types their prototypes name. The
// helpers, maps, contexts and packets are modeled after the kernel's.

// RFC 9669 eBPF opcodes.
const (
	bpfSrcK  = 0x00
	bpfSrcX  = 0x08
	bpfClass = 0x07

	bpfClsLD    = 0x00
	bpfClsLDX   = 0x01
	bpfClsST    = 0x02
	bpfClsSTX   = 0x03
	bpfClsALU   = 0x04
	bpfClsJMP   = 0x05
	bpfClsJMP32 = 0x06
	bpfClsALU64 = 0x07

	bpfOpADD  = 0x00
	bpfOpSUB  = 0x10
	bpfOpMUL  = 0x20
	bpfOpDIV  = 0x30
	bpfOpOR   = 0x40
	bpfOpAND  = 0x50
	bpfOpLSH  = 0x60
	bpfOpRSH  = 0x70
	bpfOpNEG  = 0x80
	bpfOpMOD  = 0x90
	bpfOpXOR  = 0xa0
	bpfOpMOV  = 0xb0
	bpfOpARSH = 0xc0
	bpfOpEND  = 0xd0

	bpfJmpJA   = 0x00
	bpfJmpJEQ  = 0x10
	bpfJmpJGT  = 0x20
	bpfJmpJGE  = 0x30
	bpfJmpJSET = 0x40
	bpfJmpJNE  = 0x50
	bpfJmpJSGT = 0x60
	bpfJmpJSGE = 0x70
	bpfJmpCALL = 0x80
	bpfJmpEXIT = 0x90
	bpfJmpJLT  = 0xa0
	bpfJmpJLE  = 0xb0
	bpfJmpJSLT = 0xc0
	bpfJmpJSLE = 0xd0

	bpfSizeW  = 0x00
	bpfSizeH  = 0x08
	bpfSizeB  = 0x10
	bpfSizeDW = 0x18

	bpfModeIMM    = 0x00
	bpfModeMEM    = 0x60
	bpfModeATOMIC = 0xc0

	// Atomic operations (the immediate of a BPF_ATOMIC store).
	bpfAtomicFetch   = 0x01
	bpfAtomicXchg    = 0xe0 | bpfAtomicFetch
	bpfAtomicCmpXchg = 0xf0 | bpfAtomicFetch

	bpfPseudoCallSrc = 1
	bpfPseudoMapFD   = 1
	bpfStackBytes    = 512
	// bpfMaxFrames is the Linux verifier's MAX_CALL_FRAMES: a call chain
	// is at most 8 frames deep, the entry's included.
	bpfMaxFrames = 8
	// bpfFrameRound is the unit the verifier rounds each frame's stack up
	// to when it sums a call chain's stack (interpreter rule).
	bpfFrameRound = 32
	bpfMaxInsns   = 1_000_000
	bpfMaxSteps   = 10_000_000
	// bpfMaxPacketOff is MAX_PACKET_OFF: a variable packet offset above
	// it is never in range.
	bpfMaxPacketOff = 0xffff
)

type bpfInsn struct {
	op  byte
	dst byte
	src byte
	off int16
	imm int32
}

func decodeBPF(code []byte) ([]bpfInsn, error) {
	if len(code) == 0 || len(code)%8 != 0 {
		return nil, fmt.Errorf("bpf: invalid code length %d (must be positive multiple of 8)", len(code))
	}
	n := len(code) / 8
	if n > bpfMaxInsns {
		return nil, fmt.Errorf("bpf: program has %d instructions (limit %d)", n, bpfMaxInsns)
	}
	insns := make([]bpfInsn, n)
	for i := range n {
		at := i * 8
		insns[i] = bpfInsn{
			op:  code[at],
			dst: code[at+1] & 0x0f,
			src: (code[at+1] >> 4) & 0x0f,
			off: int16(binary.LittleEndian.Uint16(code[at+2:])),
			imm: int32(binary.LittleEndian.Uint32(code[at+4:])),
		}
	}
	return insns, nil
}

// bpfHelper is a helper function's prototype: its id, the program types
// that have it (none: every type) and whether only GPL-compatible
// programs may call it.
type bpfHelper struct {
	name  string
	types []backend.BPFContext
	gpl   bool
}

// bpfHelpers are the helper functions the model implements.
var bpfHelpers = map[int32]bpfHelper{
	1:   {name: "bpf_map_lookup_elem"},
	2:   {name: "bpf_map_update_elem"},
	3:   {name: "bpf_map_delete_elem"},
	5:   {name: "bpf_ktime_get_ns"},
	6:   {name: "bpf_trace_printk", gpl: true},
	7:   {name: "bpf_get_prandom_u32"},
	8:   {name: "bpf_get_smp_processor_id"},
	14:  {name: "bpf_get_current_pid_tgid", types: []backend.BPFContext{backend.BPFKprobe, backend.BPFTracepoint}},
	23:  {name: "bpf_redirect", types: []backend.BPFContext{backend.BPFXdp}},
	26:  {name: "bpf_skb_load_bytes", types: []backend.BPFContext{backend.BPFSocket}},
	130: {name: "bpf_ringbuf_output"},
}

// bpfEnv is what the static verifier knows of a loaded program.
type bpfEnv struct {
	maps []*BPFMap
	ctx  backend.BPFContext
	gpl  bool
}

// VerifyBPF statically verifies a bare RFC 9669 instruction stream (no
// maps, no program type) under the Linux verifier's structural rules.
func VerifyBPF(code []byte) error {
	insns, err := decodeBPF(code)
	if err != nil {
		return err
	}
	return verifyBPF(insns, bpfEnv{})
}

// verifyBPF applies the Linux verifier's structural checks: defined
// opcodes and registers, read-only r10, in-bounds stack offsets, lddw
// pairs loading constants or the program's maps, helper calls the
// program type and license may make, jumps inside their subprogram,
// subprograms ending in exit or ja, no unreachable instruction (check_cfg)
// and the call-graph limits (checkBPFSubprograms).
func verifyBPF(insns []bpfInsn, env bpfEnv) error {
	n := len(insns)
	validPC := make([]bool, n)
	for i := 0; i < n; i++ {
		validPC[i] = true
		if insns[i].op == bpfClsLD|bpfSizeDW|bpfModeIMM {
			if i+1 >= n {
				return fmt.Errorf("bpf verify: pc %d: truncated LDDW", i)
			}
			if second := insns[i+1]; second.op != 0 || second.dst != 0 || second.src != 0 || second.off != 0 {
				return fmt.Errorf("bpf verify: pc %d: malformed LDDW second word", i+1)
			}
			i++
		}
	}
	subprogs := bpfSubprogStarts(insns)
	subOf := func(pc int) int {
		i, found := slices.BinarySearch(subprogs, pc)
		if !found {
			i--
		}
		return i
	}
	for _, s := range subprogs {
		if s < 0 || s >= n || !validPC[s] {
			return fmt.Errorf("bpf verify: call target %d out of bounds", s)
		}
	}
	for pc := 0; pc < n; pc++ {
		if !validPC[pc] {
			continue
		}
		in := insns[pc]
		if in.dst > 10 || in.src > 10 {
			return fmt.Errorf("bpf verify: pc %d: register out of range (dst=r%d src=r%d)", pc, in.dst, in.src)
		}
		cls := in.op & bpfClass
		writesDst := false
		switch cls {
		case bpfClsLD:
			if in.op != bpfClsLD|bpfSizeDW|bpfModeIMM {
				return fmt.Errorf("bpf verify: pc %d: unsupported LD opcode %#02x", pc, in.op)
			}
			switch in.src {
			case 0:
			case bpfPseudoMapFD:
				if in.imm < 0 || int(in.imm) >= len(env.maps) {
					return fmt.Errorf("bpf verify: pc %d: lddw of map %d; the program has %d", pc, in.imm, len(env.maps))
				}
			default:
				return fmt.Errorf("bpf verify: pc %d: lddw pseudo source %d", pc, in.src)
			}
			writesDst = true
		case bpfClsLDX:
			if in.op&0xe0 != bpfModeMEM {
				return fmt.Errorf("bpf verify: pc %d: unsupported LDX mode %#02x", pc, in.op)
			}
			if in.src == 10 {
				if err := checkBPFStackOffset(pc, int(in.off), bpfAccessSize(in.op)); err != nil {
					return err
				}
			}
			writesDst = true
		case bpfClsST, bpfClsSTX:
			switch mode := in.op & 0xe0; {
			case mode == bpfModeMEM:
			case mode == bpfModeATOMIC && cls == bpfClsSTX:
				if sz := in.op & 0x18; sz != bpfSizeW && sz != bpfSizeDW {
					return fmt.Errorf("bpf verify: pc %d: atomic access of size %d", pc, bpfAccessSize(in.op))
				}
				switch in.imm {
				case bpfOpADD, bpfOpOR, bpfOpAND, bpfOpXOR,
					bpfOpADD | bpfAtomicFetch, bpfOpOR | bpfAtomicFetch, bpfOpAND | bpfAtomicFetch, bpfOpXOR | bpfAtomicFetch,
					bpfAtomicXchg, bpfAtomicCmpXchg:
				default:
					return fmt.Errorf("bpf verify: pc %d: atomic operation %#x", pc, in.imm)
				}
			default:
				return fmt.Errorf("bpf verify: pc %d: unsupported store mode %#02x", pc, in.op)
			}
			if in.dst == 10 {
				if err := checkBPFStackOffset(pc, int(in.off), bpfAccessSize(in.op)); err != nil {
					return err
				}
			}
			if cls == bpfClsST && in.src != 0 {
				return fmt.Errorf("bpf verify: pc %d: ST with a source register", pc)
			}
		case bpfClsALU, bpfClsALU64:
			writesDst = true
			switch op := in.op & 0xf0; op {
			case bpfOpADD, bpfOpSUB, bpfOpMUL, bpfOpOR, bpfOpAND, bpfOpLSH, bpfOpRSH, bpfOpXOR, bpfOpMOV, bpfOpARSH:
				if in.off != 0 {
					return fmt.Errorf("bpf verify: pc %d: unexpected ALU offset %d", pc, in.off)
				}
			case bpfOpNEG:
				if in.op&bpfSrcX != 0 || in.off != 0 {
					return fmt.Errorf("bpf verify: pc %d: malformed NEG", pc)
				}
			case bpfOpDIV, bpfOpMOD:
				if in.off != 0 && in.off != 1 {
					return fmt.Errorf("bpf verify: pc %d: invalid DIV/MOD offset %d", pc, in.off)
				}
			case bpfOpEND:
				if in.imm != 16 && in.imm != 32 && in.imm != 64 || cls == bpfClsALU64 && in.op&bpfSrcX != 0 {
					return fmt.Errorf("bpf verify: pc %d: byte swap of %d bits", pc, in.imm)
				}
			default:
				return fmt.Errorf("bpf verify: pc %d: unsupported ALU op %#02x", pc, in.op)
			}
		case bpfClsJMP, bpfClsJMP32:
			switch op := in.op & 0xf0; op {
			case bpfJmpEXIT:
				if cls != bpfClsJMP || in.dst != 0 || in.src != 0 || in.off != 0 || in.imm != 0 {
					return fmt.Errorf("bpf verify: pc %d: malformed EXIT", pc)
				}
			case bpfJmpCALL:
				if cls != bpfClsJMP {
					return fmt.Errorf("bpf verify: pc %d: JMP32 call", pc)
				}
				if in.src == bpfPseudoCallSrc {
					break
				}
				if in.src != 0 {
					return fmt.Errorf("bpf verify: pc %d: call kind %d (kfuncs are not modeled)", pc, in.src)
				}
				h, ok := bpfHelpers[in.imm]
				switch {
				case !ok:
					return fmt.Errorf("bpf verify: pc %d: unknown helper function %d", pc, in.imm)
				case h.types != nil && !slices.Contains(h.types, env.ctx):
					return fmt.Errorf("bpf verify: pc %d: %s is not available to this program type", pc, h.name)
				case h.gpl && !env.gpl:
					return fmt.Errorf("bpf verify: pc %d: %s is GPL-only; the license is not GPL-compatible", pc, h.name)
				}
			case bpfJmpJA, bpfJmpJEQ, bpfJmpJGT, bpfJmpJGE, bpfJmpJSET, bpfJmpJNE, bpfJmpJSGT, bpfJmpJSGE, bpfJmpJLT, bpfJmpJLE, bpfJmpJSLT, bpfJmpJSLE:
				if op == bpfJmpJA && (cls != bpfClsJMP || in.imm != 0 || in.dst != 0 || in.src != 0) {
					return fmt.Errorf("bpf verify: pc %d: malformed JA", pc)
				}
				target := pc + 1 + int(in.off)
				if target < 0 || target >= n || !validPC[target] {
					return fmt.Errorf("bpf verify: pc %d: jump target %d out of bounds", pc, target)
				}
				if subOf(target) != subOf(pc) {
					return fmt.Errorf("bpf verify: pc %d: jump out of range from insn %d to %d", pc, pc, target)
				}
			default:
				return fmt.Errorf("bpf verify: pc %d: unsupported JMP op %#02x", pc, in.op)
			}
		default:
			return fmt.Errorf("bpf verify: pc %d: unsupported opcode %#02x", pc, in.op)
		}
		if writesDst && in.dst == 10 {
			return fmt.Errorf("bpf verify: pc %d: write to read-only r10", pc)
		}
	}
	// Each subprogram ends in exit or ja (the last instruction of a
	// subprogram never falls into the next one).
	for i, s := range subprogs {
		end := n
		if i+1 < len(subprogs) {
			end = subprogs[i+1]
		}
		last := end - 1
		if last > s && !validPC[last] {
			last--
		}
		if op := insns[last].op; op != bpfClsJMP|bpfJmpEXIT && op != bpfClsJMP|bpfJmpJA {
			return fmt.Errorf("bpf verify: pc %d: subprogram %d falls off its end without EXIT or JA", last, s)
		}
	}
	if err := checkBPFReachable(insns, validPC); err != nil {
		return err
	}
	return checkBPFSubprograms(insns, validPC)
}

// checkBPFReachable is check_cfg's rule: every instruction is reachable
// from the program's first, following jumps, fall-through and calls.
func checkBPFReachable(insns []bpfInsn, validPC []bool) error {
	seen := make([]bool, len(insns))
	work := []int{0}
	for len(work) > 0 {
		pc := work[len(work)-1]
		work = work[:len(work)-1]
		if pc < 0 || pc >= len(insns) || seen[pc] {
			continue
		}
		seen[pc] = true
		in := insns[pc]
		next := pc + 1
		if in.op == bpfClsLD|bpfSizeDW|bpfModeIMM {
			next++
		}
		switch cls, op := in.op&bpfClass, in.op&0xf0; {
		case cls != bpfClsJMP && cls != bpfClsJMP32:
			work = append(work, next)
		case op == bpfJmpEXIT:
		case op == bpfJmpJA:
			work = append(work, pc+1+int(in.off))
		case op == bpfJmpCALL:
			work = append(work, next)
			if in.src == bpfPseudoCallSrc {
				work = append(work, pc+1+int(in.imm))
			}
		default:
			work = append(work, next, pc+1+int(in.off))
		}
	}
	for pc := range insns {
		if validPC[pc] && !seen[pc] {
			return fmt.Errorf("bpf verify: unreachable insn %d", pc)
		}
	}
	return nil
}

// checkBPFSubprograms applies the Linux verifier's rules to the call graph
// of the subprograms (pc 0 and every call target, each running to the
// next one): no recursion, at most bpfMaxFrames frames along a chain, and
// at most bpfStackBytes of stack along a chain, each frame its deepest
// r10-relative access rounded up to bpfFrameRound bytes (one at least).
func checkBPFSubprograms(insns []bpfInsn, validPC []bool) error {
	starts := bpfSubprogStarts(insns)
	frame := make([]int, len(starts))
	callees := make([][]int, len(starts))
	for s, start := range starts {
		end := len(insns)
		if s+1 < len(starts) {
			end = starts[s+1]
		}
		depth := 1
		for pc := start; pc < end; pc++ {
			in := insns[pc]
			cls := in.op & bpfClass
			switch {
			case !validPC[pc]:
			case cls == bpfClsLDX && in.src == 10, (cls == bpfClsSTX || cls == bpfClsST) && in.dst == 10:
				depth = max(depth, -int(in.off))
			case in.op == bpfClsJMP|bpfJmpCALL && in.src == bpfPseudoCallSrc:
				t, _ := slices.BinarySearch(starts, pc+1+int(in.imm))
				callees[s] = append(callees[s], t)
			}
		}
		frame[s] = (depth + bpfFrameRound - 1) / bpfFrameRound * bpfFrameRound
	}
	const (
		unseen = iota
		active
		finished
	)
	state := make([]int, len(starts))
	frames, stack := make([]int, len(starts)), make([]int, len(starts))
	var visit func(s int) error
	visit = func(s int) error {
		switch state[s] {
		case active:
			return fmt.Errorf("bpf verify: pc %d: recursive call into its own call chain", starts[s])
		case finished:
			return nil
		}
		state[s] = active
		for _, t := range callees[s] {
			if err := visit(t); err != nil {
				return err
			}
			frames[s], stack[s] = max(frames[s], frames[t]), max(stack[s], stack[t])
		}
		state[s] = finished
		frames[s]++
		stack[s] += frame[s]
		return nil
	}
	if err := visit(0); err != nil {
		return err
	}
	if frames[0] > bpfMaxFrames {
		return fmt.Errorf("bpf verify: a call chain is %d frames deep, more than %d", frames[0], bpfMaxFrames)
	}
	if stack[0] > bpfStackBytes {
		return fmt.Errorf("bpf verify: a call chain needs %d bytes of stack, more than %d", stack[0], bpfStackBytes)
	}
	return nil
}

func bpfAccessSize(op byte) int {
	switch op & 0x18 {
	case bpfSizeB:
		return 1
	case bpfSizeH:
		return 2
	case bpfSizeW:
		return 4
	default:
		return 8
	}
}

func checkBPFStackOffset(pc, off, sz int) error {
	if off >= 0 || off < -bpfStackBytes || off+sz > 0 {
		return fmt.Errorf("bpf verify: pc %d: stack access [%d..%d) outside [-%d, 0)", pc, off, off+sz, bpfStackBytes)
	}
	if off%sz != 0 {
		return fmt.Errorf("bpf verify: pc %d: unaligned %d-byte stack access at %d", pc, sz, off)
	}
	return nil
}

// BPFRun is the input of one run of a loaded program: its context.
type BPFRun struct {
	// Packet is an XDP program's or a socket filter's packet; an XDP
	// program may rewrite it (BPFResult.Packet).
	Packet []byte
	// IngressIfindex and RxQueueIndex fill struct xdp_md; Skb the u32
	// fields of a socket filter's struct __sk_buff by offset/4 (len,
	// offset 0, is the packet's length).
	IngressIfindex, RxQueueIndex uint32
	Skb                          [18]uint32
	// Regs is a kprobe's struct pt_regs (x86-64), by offset/8.
	Regs [21]uint64
	// Record is a tracepoint's record.
	Record []byte
	// CPU runs the program (bpf_get_smp_processor_id, per-CPU maps);
	// PidTgid is bpf_get_current_pid_tgid's; Time the first
	// bpf_ktime_get_ns, each call a nanosecond later.
	CPU     uint32
	PidTgid uint64
	Time    uint64
	// Args are r1–r5 of a program without a context type.
	Args []uint64
}

// BPFResult is what a run returns: r0, the packet as the program left
// it, the trace_printk lines and the redirect target (-1 for none).
type BPFResult struct {
	Return   uint64
	Packet   []byte
	Trace    []string
	Redirect int64
	Steps    int
}

// RunBPFRaw loads an EM_BPF ELF object and runs it once with r1–r5 set
// to args (a program without a context type) or an empty context,
// returning r0.
func RunBPFRaw(elfBytes []byte, args ...uint64) (uint64, error) {
	o, err := LoadBPFObject(elfBytes)
	if err != nil {
		return 0, err
	}
	r, err := o.Run(BPFRun{Args: args})
	return r.Return, err
}

// RunBPF loads and runs an EM_BPF ELF object and returns its Outcome
// (with exit code equal to r0 & 0xff, matching POSIX exit status
// semantics).
func RunBPF(elfBytes []byte, args ...uint64) (Outcome, error) {
	v, err := RunBPFRaw(elfBytes, args...)
	if err != nil {
		return Outcome{}, err
	}
	return Outcome{Exit: int(v & 0xff)}, nil
}

// bpfKind is the verifier's type of a register or spilled stack slot.
type bpfKind uint8

const (
	bpfUninit bpfKind = iota
	bpfScalar
	bpfCtx
	bpfStackPtr
	bpfPacket
	bpfPacketEnd
	bpfMapPtr
	bpfMapValue
	bpfMapValueOrNull
)

var bpfKindNames = [...]string{"uninitialized", "scalar", "ctx", "fp", "pkt", "pkt_end", "map_ptr", "map_value", "map_value_or_null"}

// bpfVal is a typed register: a scalar's value, or a pointer's region
// (frame, map, element and CPU) and offset in v. id ties the copies of
// one lookup result, which a null check converts together. A varying
// value is one the verifier knows only by its bounds (bpfbounds.go): a
// scalar's, or a pointer's offset's.
type bpfVal struct {
	kind bpfKind
	v    uint64
	ref  int
	elem int
	cpu  int
	id   int
	vary bool
	tz   uint8
	smin int64
	smax int64
	umin uint64
	umax uint64
}

func bpfScalarVal(v uint64) bpfVal { return bpfVal{kind: bpfScalar, v: v} }

func (v bpfVal) pointer() bool { return v.kind > bpfScalar }

type bpfFrame struct {
	retPC int
	saved [4]bpfVal // r6..r9
	stack [bpfStackBytes]byte
	init  [bpfStackBytes]bool
	spill [bpfStackBytes / 8]bpfVal // pointers spilled to 8-byte slots
	// scalar holds the scalars spilled whole to 8-byte slots, with their
	// bounds (kind bpfScalar; uninitialized elsewhere).
	scalar [bpfStackBytes / 8]bpfVal
}

// bpfVM is one run of a loaded program.
type bpfVM struct {
	o         *BPFObject
	in        *BPFRun
	regs      [11]bpfVal
	frames    []*bpfFrame
	ctx       []byte
	pkt       []byte
	pktProven int // bytes of the packet a comparison with data_end proved
	nextID    int
	clock     uint64
	out       BPFResult
}

// Run executes the program once; the maps keep their state across runs.
func (o *BPFObject) Run(in BPFRun) (BPFResult, error) {
	if in.CPU >= BPFNumCPU {
		return BPFResult{}, fmt.Errorf("bpf run: CPU %d of %d", in.CPU, BPFNumCPU)
	}
	vm := &bpfVM{o: o, in: &in, pkt: append([]byte(nil), in.Packet...), clock: in.Time, out: BPFResult{Redirect: -1}}
	vm.frames = []*bpfFrame{{}}
	vm.regs[10] = bpfVal{kind: bpfStackPtr}
	switch o.Context {
	case backend.BPFNoContext:
		for i := range 5 {
			vm.regs[1+i] = bpfScalarVal(0)
			if i < len(in.Args) {
				vm.regs[1+i] = bpfScalarVal(in.Args[i])
			}
		}
	case backend.BPFXdp:
		vm.ctx = make([]byte, 24)
		binary.LittleEndian.PutUint32(vm.ctx[12:], in.IngressIfindex)
		binary.LittleEndian.PutUint32(vm.ctx[16:], in.RxQueueIndex)
		vm.regs[1] = bpfVal{kind: bpfCtx}
	case backend.BPFSocket:
		vm.ctx = make([]byte, 4*len(in.Skb))
		for i, v := range in.Skb {
			binary.LittleEndian.PutUint32(vm.ctx[4*i:], v)
		}
		binary.LittleEndian.PutUint32(vm.ctx, uint32(len(vm.pkt)))
		vm.regs[1] = bpfVal{kind: bpfCtx}
	case backend.BPFKprobe:
		vm.ctx = make([]byte, 8*len(in.Regs))
		for i, v := range in.Regs {
			binary.LittleEndian.PutUint64(vm.ctx[8*i:], v)
		}
		vm.regs[1] = bpfVal{kind: bpfCtx}
	case backend.BPFTracepoint:
		vm.ctx = append([]byte(nil), in.Record...)
		vm.regs[1] = bpfVal{kind: bpfCtx}
	}
	r0, err := vm.run()
	vm.out.Return, vm.out.Packet = r0, vm.pkt
	return vm.out, err
}

func (vm *bpfVM) frame() *bpfFrame { return vm.frames[len(vm.frames)-1] }

// read is register r, which must be initialized.
func (vm *bpfVM) read(r byte) (bpfVal, error) {
	if vm.regs[r].kind == bpfUninit {
		return bpfVal{}, fmt.Errorf("R%d !read_ok", r)
	}
	return vm.regs[r], nil
}

func (vm *bpfVM) run() (uint64, error) {
	insns := vm.o.insns
	pc := 0
	for steps := 0; steps < bpfMaxSteps; steps++ {
		vm.out.Steps = steps
		if pc < 0 || pc >= len(insns) {
			return 0, fmt.Errorf("bpf exec: pc %d out of bounds", pc)
		}
		next, done, err := vm.step(pc)
		if err != nil {
			return 0, fmt.Errorf("bpf exec pc %d%s: %w", pc, vm.lineOf(pc), err)
		}
		if done {
			return vm.regs[0].v, nil
		}
		pc = next
	}
	return 0, fmt.Errorf("bpf exec: exceeded %d instruction limit", bpfMaxSteps)
}

// lineOf is the source line of pc, from the program's line_info.
func (vm *bpfVM) lineOf(pc int) string {
	lines := vm.o.Lines
	i, found := slices.BinarySearchFunc(lines, pc, func(l BPFLine, pc int) int { return l.Insn - pc })
	if !found {
		i--
	}
	if i < 0 || i >= len(lines) {
		return ""
	}
	return fmt.Sprintf(" (%s:%d)", lines[i].File, lines[i].Line)
}

// step executes the instruction at pc; done reports the program's exit.
func (vm *bpfVM) step(pc int) (next int, done bool, err error) {
	in := vm.o.insns[pc]
	cls := in.op & bpfClass
	switch cls {
	case bpfClsLD:
		if in.src == bpfPseudoMapFD {
			vm.regs[in.dst] = bpfVal{kind: bpfMapPtr, ref: int(in.imm)}
		} else {
			lo := uint64(uint32(in.imm))
			hi := uint64(uint32(vm.o.insns[pc+1].imm))
			vm.regs[in.dst] = bpfScalarVal(lo | hi<<32)
		}
		return pc + 2, false, nil
	case bpfClsLDX:
		base, err := vm.read(in.src)
		if err != nil {
			return 0, false, err
		}
		v, err := vm.load(base, int64(in.off), bpfAccessSize(in.op))
		if err != nil {
			return 0, false, err
		}
		vm.regs[in.dst] = v
	case bpfClsST, bpfClsSTX:
		base, err := vm.read(in.dst)
		if err != nil {
			return 0, false, err
		}
		val := bpfScalarVal(uint64(int64(in.imm)))
		if cls == bpfClsSTX {
			if val, err = vm.read(in.src); err != nil {
				return 0, false, err
			}
		}
		if in.op&0xe0 == bpfModeATOMIC {
			err = vm.atomic(in, base, val)
		} else {
			err = vm.store(base, int64(in.off), bpfAccessSize(in.op), val, cls == bpfClsSTX)
		}
		if err != nil {
			return 0, false, err
		}
	case bpfClsALU64, bpfClsALU:
		if err := vm.alu(in); err != nil {
			return 0, false, err
		}
	case bpfClsJMP, bpfClsJMP32:
		switch op := in.op & 0xf0; op {
		case bpfJmpEXIT:
			r0, err := vm.read(0)
			if err != nil {
				return 0, false, err
			}
			if len(vm.frames) == 1 {
				if r0.kind != bpfScalar {
					return 0, false, fmt.Errorf("R0 leaks addr as return value (%s)", bpfKindNames[r0.kind])
				}
				return 0, true, nil
			}
			top := vm.frame()
			vm.frames = vm.frames[:len(vm.frames)-1]
			for i := range 4 {
				vm.regs[6+i] = top.saved[i]
			}
			for r := 1; r <= 5; r++ {
				vm.regs[r] = bpfVal{}
			}
			vm.regs[10] = bpfVal{kind: bpfStackPtr, ref: len(vm.frames) - 1}
			return top.retPC, false, nil
		case bpfJmpCALL:
			if in.src == bpfPseudoCallSrc {
				if len(vm.frames) >= bpfMaxFrames {
					return 0, false, fmt.Errorf("call stack overflow (%d frames)", bpfMaxFrames)
				}
				f := &bpfFrame{retPC: pc + 1}
				for i := range 4 {
					f.saved[i] = vm.regs[6+i]
					vm.regs[6+i] = bpfVal{}
				}
				vm.regs[0] = bpfVal{}
				vm.frames = append(vm.frames, f)
				vm.regs[10] = bpfVal{kind: bpfStackPtr, ref: len(vm.frames) - 1}
				return pc + 1 + int(in.imm), false, nil
			}
			if err := vm.helper(in.imm); err != nil {
				return 0, false, err
			}
		case bpfJmpJA:
			return pc + 1 + int(in.off), false, nil
		default:
			taken, err := vm.branch(in)
			if err != nil {
				return 0, false, err
			}
			if taken {
				return pc + 1 + int(in.off), false, nil
			}
		}
	default:
		return 0, false, fmt.Errorf("unsupported opcode %#02x", in.op)
	}
	return pc + 1, false, nil
}

// memory is the bytes [off, off+size) a pointer reaches, checked like
// the verifier checks the access; frame and at locate a stack access. A
// stack access is aligned and inside the stack over the whole range its
// pointer's offset may take; a read, or a write at a varying offset,
// needs every byte it may touch initialized and no spilled pointer among
// them (check_stack_range_initialized and check_stack_write_var_off
// without allow_uninit_stack and allow_ptr_leaks).
func (vm *bpfVM) memory(p bpfVal, off int64, size int, write bool) (mem []byte, frame *bpfFrame, at int, err error) {
	addr := int64(p.v) + off
	lo, hi := p.sRange()
	if lo < -(1<<29) || hi > 1<<29 {
		return nil, nil, 0, fmt.Errorf("invalid unbounded variable-offset access to %s", bpfKindNames[p.kind])
	}
	lo, hi = lo+off, hi+off
	switch p.kind {
	case bpfStackPtr:
		f := vm.frames[p.ref]
		at = int(addr) + bpfStackBytes
		if lo < -bpfStackBytes || hi+int64(size) > 0 {
			if p.known() {
				return nil, nil, 0, fmt.Errorf("invalid stack access off=%d size=%d", addr, size)
			}
			return nil, nil, 0, fmt.Errorf("invalid variable-offset stack access off=[%d, %d] size=%d", lo, hi, size)
		}
		if off%int64(size) != 0 || p.lowZeros() < bits.TrailingZeros(uint(size)) {
			return nil, nil, 0, fmt.Errorf("misaligned stack access off=[%d, %d] size=%d", lo, hi, size)
		}
		switch {
		case p.vary:
			from, to := int(lo)+bpfStackBytes, int(hi)+size+bpfStackBytes
			for i := from; i < to; i++ {
				if !f.init[i] {
					return nil, nil, 0, fmt.Errorf("invalid variable-offset stack access off=[%d, %d] size=%d: byte %d is uninitialized", lo, hi, size, i-bpfStackBytes)
				}
				if f.spill[i/8].kind != bpfUninit {
					return nil, nil, 0, fmt.Errorf("spilled %s in range of a variable-offset stack access off=[%d, %d]", bpfKindNames[f.spill[i/8].kind], lo, hi)
				}
			}
			if write {
				// Any slot of the range may change: none keeps a
				// spilled scalar's bounds.
				for s := from / 8; s <= (to-1)/8; s++ {
					f.scalar[s] = bpfVal{}
				}
			}
		case !write:
			for i := at; i < at+size; i++ {
				if !f.init[i] {
					return nil, nil, 0, fmt.Errorf("invalid read from stack off %d+%d size %d", addr, i-at, size)
				}
			}
		}
		return f.stack[at : at+size], f, at, nil
	case bpfPacket:
		if write && vm.o.Context != backend.BPFXdp {
			return nil, nil, 0, fmt.Errorf("cannot write into packet")
		}
		if addr < 0 || addr+int64(size) > int64(vm.pktProven) {
			return nil, nil, 0, fmt.Errorf("invalid access to packet, off=%d size=%d, R range=%d (not proven by a comparison with data_end)", addr, size, vm.pktProven)
		}
		return vm.pkt[addr : addr+int64(size)], nil, 0, nil
	case bpfMapValue:
		m := vm.o.Maps[p.ref]
		if lo < 0 || hi+int64(size) > int64(m.ValueSize) {
			return nil, nil, 0, fmt.Errorf("invalid access to map value, value_size=%d off=[%d, %d] size=%d", m.ValueSize, lo, hi, size)
		}
		return m.value(p.elem, p.cpu)[addr : addr+int64(size)], nil, 0, nil
	case bpfMapValueOrNull:
		return nil, nil, 0, fmt.Errorf("invalid mem access 'map_value_or_null' (the lookup's result is not compared with null)")
	}
	return nil, nil, 0, fmt.Errorf("invalid mem access '%s'", bpfKindNames[p.kind])
}

func bpfGet(b []byte) uint64 {
	switch len(b) {
	case 1:
		return uint64(b[0])
	case 2:
		return uint64(binary.LittleEndian.Uint16(b))
	case 4:
		return uint64(binary.LittleEndian.Uint32(b))
	}
	return binary.LittleEndian.Uint64(b)
}

func bpfPut(b []byte, v uint64) {
	switch len(b) {
	case 1:
		b[0] = byte(v)
	case 2:
		binary.LittleEndian.PutUint16(b, uint16(v))
	case 4:
		binary.LittleEndian.PutUint32(b, uint32(v))
	default:
		binary.LittleEndian.PutUint64(b, v)
	}
}

// load reads size bytes at p+off: a pointer or a scalar spilled whole to
// a slot fills back as it was spilled; anything else is a scalar the
// verifier knows only by its width.
func (vm *bpfVM) load(p bpfVal, off int64, size int) (bpfVal, error) {
	if p.kind == bpfCtx {
		return vm.ctxLoad(int64(p.v)+off, size)
	}
	mem, f, at, err := vm.memory(p, off, size, false)
	if err != nil {
		return bpfVal{}, err
	}
	if f != nil && !p.vary {
		spill := f.spill[at/8]
		switch {
		case spill.kind == bpfUninit:
		case size == 8 && at%8 == 0:
			return spill, nil // a pointer filled back
		default:
			return bpfVal{}, fmt.Errorf("invalid size of register fill: %d bytes of a spilled %s", size, bpfKindNames[spill.kind])
		}
		if s := f.scalar[at/8]; s.kind == bpfScalar && size == 8 && at%8 == 0 {
			return s, nil
		}
	}
	return bpfWidth(bpfGet(mem), 8*size), nil
}

// store writes the low size bytes of v at p+off; a register (reg)
// spilled whole to a stack slot keeps what the verifier knows of it.
func (vm *bpfVM) store(p bpfVal, off int64, size int, v bpfVal, reg bool) error {
	if p.kind == bpfCtx {
		return fmt.Errorf("invalid bpf_context access: the context is read-only")
	}
	if v.pointer() && p.vary {
		return fmt.Errorf("R%s stored at a variable stack offset", bpfKindNames[v.kind])
	}
	mem, f, at, err := vm.memory(p, off, size, true)
	if err != nil {
		return err
	}
	if v.pointer() {
		if f == nil {
			return fmt.Errorf("R%s leaks addr into %s", bpfKindNames[v.kind], bpfKindNames[p.kind])
		}
		if size != 8 || at%8 != 0 {
			return fmt.Errorf("invalid size of register spill: %d bytes of a %s", size, bpfKindNames[v.kind])
		}
	}
	bpfPut(mem, v.v)
	if f != nil {
		for i := at; i < at+size; i++ {
			f.init[i] = true
		}
		for s := at / 8; s <= (at+size-1)/8; s++ {
			f.spill[s], f.scalar[s] = bpfVal{}, bpfVal{}
		}
		switch {
		case v.pointer():
			f.spill[at/8] = v
		case reg && !p.vary && size == 8 && at%8 == 0:
			f.scalar[at/8] = v
		}
	}
	return nil
}

// atomic performs a BPF_ATOMIC operation.
func (vm *bpfVM) atomic(in bpfInsn, p bpfVal, src bpfVal) error {
	if src.pointer() {
		return fmt.Errorf("atomic operation on a pointer value")
	}
	if p.kind != bpfStackPtr && p.kind != bpfMapValue {
		return fmt.Errorf("atomic access to '%s'", bpfKindNames[p.kind])
	}
	size := bpfAccessSize(in.op)
	mem, f, at, err := vm.memory(p, int64(in.off), size, false)
	if err != nil {
		return err
	}
	if f != nil && f.spill[at/8].kind != bpfUninit {
		return fmt.Errorf("atomic operation on a spilled pointer")
	}
	if f != nil {
		f.scalar[at/8] = bpfVal{}
	}
	old := bpfGet(mem)
	var val uint64
	switch in.imm &^ bpfAtomicFetch {
	case bpfOpADD:
		val = old + src.v
	case bpfOpOR:
		val = old | src.v
	case bpfOpAND:
		val = old & src.v
	case bpfOpXOR:
		val = old ^ src.v
	case bpfAtomicXchg &^ bpfAtomicFetch:
		val = src.v
	case bpfAtomicCmpXchg &^ bpfAtomicFetch:
		r0, err := vm.read(0)
		if err != nil {
			return err
		}
		val = old
		if old == r0.v&(1<<(8*size)-1|^uint64(0)*uint64(size/8)) {
			val = src.v
		}
		vm.regs[0] = bpfWidth(old, 8*size)
		bpfPut(mem, val)
		return nil
	}
	bpfPut(mem, val)
	if in.imm&bpfAtomicFetch != 0 {
		vm.regs[in.src] = bpfWidth(old, 8*size)
	}
	return nil
}

// ctxLoad reads a context field, as the verifier admits per program
// type; the packet pointers of xdp_md become typed pointers.
func (vm *bpfVM) ctxLoad(off int64, size int) (bpfVal, error) {
	bad := func() (bpfVal, error) {
		return bpfVal{}, fmt.Errorf("invalid bpf_context access off=%d size=%d", off, size)
	}
	if off < 0 || off%int64(size) != 0 || off+int64(size) > int64(len(vm.ctx)) {
		return bad()
	}
	switch vm.o.Context {
	case backend.BPFXdp:
		if size != 4 {
			return bad()
		}
		switch off {
		case 0, 8: // data, data_meta (no metadata: data_meta = data)
			return bpfVal{kind: bpfPacket}, nil
		case 4:
			return bpfVal{kind: bpfPacketEnd}, nil
		}
	case backend.BPFSocket:
		if size != 4 || off > 68 {
			return bad() // data and data_end are not a socket filter's
		}
	case backend.BPFKprobe:
		if size != 8 {
			return bad()
		}
	}
	return bpfWidth(bpfGet(vm.ctx[off:off+int64(size)]), 8*size), nil
}

// alu executes an ALU or ALU64 instruction with the verifier's pointer
// arithmetic rules.
func (vm *bpfVM) alu(in bpfInsn) error {
	is64 := in.op&bpfClass == bpfClsALU64
	op := in.op & 0xf0
	src := bpfScalarVal(uint64(int64(in.imm)))
	if in.op&bpfSrcX != 0 && op != bpfOpEND && op != bpfOpNEG {
		var err error
		if src, err = vm.read(in.src); err != nil {
			return err
		}
	}
	if op == bpfOpMOV {
		if !is64 && src.pointer() {
			return fmt.Errorf("R%d partial copy of pointer", in.src)
		}
		if !is64 {
			src = bpfALUBounds(bpfOpMOV, 0, false, src, src, uint64(uint32(src.v)))
		}
		vm.regs[in.dst] = src
		return nil
	}
	dst, err := vm.read(in.dst)
	if err != nil {
		return err
	}
	if dst.pointer() || src.pointer() {
		v, err := vm.pointerALU(in, is64, op, dst, src)
		if err != nil {
			return err
		}
		vm.regs[in.dst] = v
		return vm.checkBounds(in.dst)
	}
	if op == bpfOpEND {
		swapped := bpfByteSwap(dst.v, in.imm, is64 || in.op&bpfSrcX != 0)
		vm.regs[in.dst] = bpfScalarVal(swapped)
		if !dst.known() {
			vm.regs[in.dst] = bpfWidth(swapped, int(in.imm))
		}
		return vm.checkBounds(in.dst)
	}
	var r uint64
	if is64 {
		r, err = bpfALU64(op, in.off, dst.v, src.v)
	} else {
		var r32 uint32
		r32, err = bpfALU32(op, in.off, uint32(dst.v), uint32(src.v))
		r = uint64(r32)
	}
	if err != nil {
		return err
	}
	vm.regs[in.dst] = bpfALUBounds(op, in.off, is64, dst, src, r)
	return vm.checkBounds(in.dst)
}

// checkBounds reports a model defect: register r's value outside what it
// claims the verifier knows of it.
func (vm *bpfVM) checkBounds(r byte) error {
	if v := vm.regs[r]; !v.consistent() {
		return fmt.Errorf("bpf model: R%d = %#x outside its tracked bounds [%d, %d] [%d, %d] (%d low zeros)", r, v.v, v.smin, v.smax, v.umin, v.umax, v.tz)
	}
	return nil
}

// bpfByteSwap is BPF_END: to big-endian (or, for ALU64, an unconditional
// swap) of the low bits, zero-extended; to little-endian truncates.
func bpfByteSwap(v uint64, width int32, swap bool) uint64 {
	switch width {
	case 16:
		if swap {
			return uint64(bits.ReverseBytes16(uint16(v)))
		}
		return uint64(uint16(v))
	case 32:
		if swap {
			return uint64(bits.ReverseBytes32(uint32(v)))
		}
		return uint64(uint32(v))
	}
	if swap {
		return bits.ReverseBytes64(v)
	}
	return v
}

// pointerALU is the arithmetic the verifier admits on pointers: a stack,
// packet or map value pointer plus or minus a scalar, a scalar plus such
// a pointer, and the difference of two pointers into the same region.
func (vm *bpfVM) pointerALU(in bpfInsn, is64 bool, op byte, dst, src bpfVal) (bpfVal, error) {
	movable := func(v bpfVal) bool {
		return v.kind == bpfStackPtr || v.kind == bpfPacket || v.kind == bpfMapValue
	}
	switch {
	case !is64:
		return bpfVal{}, fmt.Errorf("R%d 32-bit pointer arithmetic prohibited", in.dst)
	case op == bpfOpADD && movable(dst) && !src.pointer():
		return bpfOffset(dst, src, false), nil
	case op == bpfOpSUB && movable(dst) && !src.pointer():
		return bpfOffset(dst, src, true), nil
	case op == bpfOpADD && !dst.pointer() && movable(src):
		return bpfOffset(src, dst, false), nil
	case op == bpfOpSUB && dst.kind == src.kind && movable(dst) && dst.ref == src.ref && dst.elem == src.elem:
		return bpfUnknown(dst.v - src.v), nil
	case dst.pointer() && !movable(dst):
		return bpfVal{}, fmt.Errorf("R%d pointer arithmetic on %s prohibited", in.dst, bpfKindNames[dst.kind])
	}
	return bpfVal{}, fmt.Errorf("R%d pointer arithmetic with op %#02x prohibited (%s, %s)", in.dst, op, bpfKindNames[dst.kind], bpfKindNames[src.kind])
}

// branch decides a conditional jump. Comparisons involving pointers are
// the verifier's: a lookup result with zero (the null check), a packet
// pointer with the packet's end (whose outcome proves the packet's
// length up to the pointer), and two pointers into one region. A 64-bit
// comparison of a scalar with a constant bounds the scalar on the edge
// taken.
func (vm *bpfVM) branch(in bpfInsn) (bool, error) {
	is32 := in.op&bpfClass == bpfClsJMP32
	op := in.op & 0xf0
	dst, err := vm.read(in.dst)
	if err != nil {
		return false, err
	}
	src := bpfScalarVal(uint64(int64(in.imm)))
	if in.op&bpfSrcX != 0 {
		if src, err = vm.read(in.src); err != nil {
			return false, err
		}
	}
	if !dst.pointer() && !src.pointer() {
		lhs, rhs := dst.v, src.v
		if is32 && in.op&bpfSrcX == 0 {
			rhs = uint64(uint32(in.imm))
		}
		taken := bpfCond(op, is32, lhs, rhs)
		if !is32 && src.known() {
			vm.regs[in.dst] = bpfRefine(dst, op, src.v, taken)
			if err := vm.checkBounds(in.dst); err != nil {
				return false, err
			}
		}
		return taken, nil
	}
	if is32 {
		return false, fmt.Errorf("R%d 32-bit comparison of a pointer", in.dst)
	}
	switch {
	case dst.kind == bpfMapValueOrNull && !src.pointer() && src.v == 0 && (op == bpfJmpJEQ || op == bpfJmpJNE):
		null := dst.elem < 0
		vm.markNull(dst.id, null)
		return null == (op == bpfJmpJEQ), nil
	case dst.kind == bpfPacket && src.kind == bpfPacketEnd, dst.kind == bpfPacketEnd && src.kind == bpfPacket:
		p, swapped := dst, false
		if dst.kind == bpfPacketEnd {
			p, swapped = src, true
		}
		at, end := int64(p.v), int64(len(vm.pkt))
		lhs, rhs := at, end
		if swapped {
			lhs, rhs = end, at
		}
		var taken bool
		switch op {
		case bpfJmpJGT:
			taken = lhs > rhs
		case bpfJmpJGE:
			taken = lhs >= rhs
		case bpfJmpJLT:
			taken = lhs < rhs
		case bpfJmpJLE:
			taken = lhs <= rhs
		default:
			return false, fmt.Errorf("packet pointer comparison %#02x proves nothing", op)
		}
		if at <= end && at >= 0 {
			vm.pktProven = max(vm.pktProven, int(at))
		}
		return taken, nil
	case dst.kind == src.kind && dst.ref == src.ref && dst.elem == src.elem && (dst.kind == bpfStackPtr || dst.kind == bpfPacket || dst.kind == bpfMapValue):
		return bpfCond(op, false, dst.v, src.v), nil
	}
	return false, fmt.Errorf("R%d comparison of %s with %s prohibited", in.dst, bpfKindNames[dst.kind], bpfKindNames[src.kind])
}

// markNull converts every copy of lookup result id, in the registers and
// the current frame's spills, after its null check.
func (vm *bpfVM) markNull(id int, null bool) {
	conv := func(v *bpfVal) {
		if v.kind != bpfMapValueOrNull || v.id != id {
			return
		}
		if null {
			*v = bpfScalarVal(0)
		} else {
			v.kind = bpfMapValue
		}
	}
	for i := range vm.regs {
		conv(&vm.regs[i])
	}
	for _, f := range vm.frames {
		for i := range f.spill {
			conv(&f.spill[i])
		}
	}
}

// argMap is helper argument r, a map pointer.
func (vm *bpfVM) argMap(r byte) (*BPFMap, error) {
	v, err := vm.read(r)
	if err != nil {
		return nil, err
	}
	if v.kind != bpfMapPtr {
		return nil, fmt.Errorf("R%d type=%s expected=map_ptr", r, bpfKindNames[v.kind])
	}
	return vm.o.Maps[v.ref], nil
}

// argMem is helper argument r, a pointer to n bytes of stack or map
// value (initialized unless the helper writes them).
func (vm *bpfVM) argMem(r byte, n int, write bool) ([]byte, error) {
	v, err := vm.read(r)
	if err != nil {
		return nil, err
	}
	if v.kind != bpfStackPtr && v.kind != bpfMapValue {
		return nil, fmt.Errorf("R%d type=%s expected=fp, map_value", r, bpfKindNames[v.kind])
	}
	if n <= 0 {
		return nil, fmt.Errorf("R%d: a zero-size access", r)
	}
	mem, f, at, err := vm.memory(v, 0, n, write)
	if err != nil {
		return nil, err
	}
	if write && f != nil {
		for i := at; i < at+n; i++ {
			f.init[i] = true
		}
		for s := at / 8; s <= (at+n-1)/8; s++ {
			f.spill[s], f.scalar[s] = bpfVal{}, bpfVal{}
		}
	} else if f != nil {
		for s := at / 8; s <= (at+n-1)/8; s++ {
			if f.spill[s].kind != bpfUninit {
				return nil, fmt.Errorf("R%d: a helper reads a spilled pointer", r)
			}
		}
	}
	return mem, nil
}

// argScalar is helper argument r, a scalar.
func (vm *bpfVM) argScalar(r byte) (uint64, error) {
	v, err := vm.read(r)
	if err != nil {
		return 0, err
	}
	if v.kind != bpfScalar {
		return 0, fmt.Errorf("R%d type=%s expected=scalar", r, bpfKindNames[v.kind])
	}
	return v.v, nil
}

// helper calls helper function id: the arguments are checked against its
// prototype, r1–r5 are clobbered and r0 is its result, a scalar the
// verifier knows nothing of or a pointer.
func (vm *bpfVM) helper(id int32) error {
	r0, err := vm.callHelper(id)
	if err != nil {
		return fmt.Errorf("%s: %w", bpfHelpers[id].name, err)
	}
	for r := 1; r <= 5; r++ {
		vm.regs[r] = bpfVal{}
	}
	if r0.kind == bpfScalar {
		r0 = bpfUnknown(r0.v)
	}
	vm.regs[0] = r0
	return nil
}

func (vm *bpfVM) callHelper(id int32) (bpfVal, error) {
	cpu := int(vm.in.CPU)
	switch id {
	case 1, 2, 3: // map_lookup_elem, map_update_elem, map_delete_elem
		m, err := vm.argMap(1)
		if err != nil {
			return bpfVal{}, err
		}
		if m.Type == BPFMapRingBuf {
			return bpfVal{}, fmt.Errorf("a ring buffer has no elements")
		}
		key, err := vm.argMem(2, int(m.KeySize), false)
		if err != nil {
			return bpfVal{}, err
		}
		switch id {
		case 1:
			vm.nextID++
			e, ok := m.find(key)
			if !ok {
				e = -1
			}
			return bpfVal{kind: bpfMapValueOrNull, ref: slices.Index(vm.o.Maps, m), elem: e, cpu: cpu, id: vm.nextID}, nil
		case 2:
			value, err := vm.argMem(3, int(m.ValueSize), false)
			if err != nil {
				return bpfVal{}, err
			}
			flags, err := vm.argScalar(4)
			if err != nil {
				return bpfVal{}, err
			}
			return bpfScalarVal(uint64(m.update(key, value, flags, cpu))), nil
		}
		return bpfScalarVal(uint64(m.delete(key))), nil
	case 5: // ktime_get_ns
		t := vm.clock
		vm.clock++
		return bpfScalarVal(t), nil
	case 6: // trace_printk
		size, err := vm.argScalar(2)
		if err != nil {
			return bpfVal{}, err
		}
		format, err := vm.argMem(1, int(size), false)
		if err != nil {
			return bpfVal{}, err
		}
		var args [3]uint64
		for i := range args {
			if vm.regs[3+i].kind != bpfUninit {
				if args[i], err = vm.argScalar(byte(3 + i)); err != nil {
					return bpfVal{}, err
				}
			}
		}
		line, err := bpfPrintk(format, args)
		if err != nil {
			return bpfScalarVal(uint64(-errnoEINVAL & math.MaxUint64)), nil
		}
		vm.out.Trace = append(vm.out.Trace, line)
		return bpfScalarVal(uint64(len(line))), nil
	case 7: // get_prandom_u32: xorshift64*, seeded per object
		x := vm.o.rng
		x ^= x >> 12
		x ^= x << 25
		x ^= x >> 27
		vm.o.rng = x
		return bpfScalarVal((x * 0x2545f4914f6cdd1d) >> 32), nil
	case 8: // get_smp_processor_id
		return bpfScalarVal(uint64(vm.in.CPU)), nil
	case 14: // get_current_pid_tgid
		return bpfScalarVal(vm.in.PidTgid), nil
	case 23: // redirect
		ifindex, err := vm.argScalar(1)
		if err != nil {
			return bpfVal{}, err
		}
		flags, err := vm.argScalar(2)
		if err != nil {
			return bpfVal{}, err
		}
		if flags != 0 {
			return bpfScalarVal(0), nil // XDP_ABORTED
		}
		vm.out.Redirect = int64(uint32(ifindex))
		return bpfScalarVal(4), nil // XDP_REDIRECT
	case 26: // skb_load_bytes
		if v, err := vm.read(1); err != nil || v.kind != bpfCtx {
			return bpfVal{}, fmt.Errorf("R1 is not the context")
		}
		off, err := vm.argScalar(2)
		if err != nil {
			return bpfVal{}, err
		}
		n, err := vm.argScalar(4)
		if err != nil {
			return bpfVal{}, err
		}
		to, err := vm.argMem(3, int(n), true)
		if err != nil {
			return bpfVal{}, err
		}
		if off > math.MaxInt32 || off+n > uint64(len(vm.pkt)) {
			clear(to)
			return bpfScalarVal(uint64(-errnoEFAULT & math.MaxUint64)), nil
		}
		copy(to, vm.pkt[off:off+n])
		return bpfScalarVal(0), nil
	case 130: // ringbuf_output
		m, err := vm.argMap(1)
		if err != nil {
			return bpfVal{}, err
		}
		if m.Type != BPFMapRingBuf {
			return bpfVal{}, fmt.Errorf("map %s is no ring buffer", m.Name)
		}
		n, err := vm.argScalar(3)
		if err != nil {
			return bpfVal{}, err
		}
		data, err := vm.argMem(2, int(n), false)
		if err != nil {
			return bpfVal{}, err
		}
		if _, err := vm.argScalar(4); err != nil {
			return bpfVal{}, err
		}
		return bpfScalarVal(uint64(m.output(data))), nil
	}
	return bpfVal{}, fmt.Errorf("helper %d is not modeled", id)
}

// bpfPrintk formats like bpf_trace_printk: at most three conversions of
// %d %i %u %x %X %c (32-bit; l or ll: 64-bit) and %%; the format must be
// NUL-terminated within its size.
func bpfPrintk(format []byte, args [3]uint64) (string, error) {
	end := slices.Index(format, 0)
	if end < 0 {
		return "", fmt.Errorf("format is not NUL-terminated")
	}
	f := format[:end]
	var b strings.Builder
	n := 0
	for i := 0; i < len(f); i++ {
		if f[i] != '%' {
			b.WriteByte(f[i])
			continue
		}
		i++
		if i < len(f) && f[i] == '%' {
			b.WriteByte('%')
			continue
		}
		wide := false
		for k := 0; k < 2 && i < len(f) && f[i] == 'l'; k++ {
			wide = true
			i++
		}
		if i >= len(f) || n == 3 {
			return "", fmt.Errorf("bad format")
		}
		a := args[n]
		n++
		if !wide {
			a = uint64(uint32(a))
		}
		switch f[i] {
		case 'd', 'i':
			if wide {
				b.WriteString(strconv.FormatInt(int64(a), 10))
			} else {
				b.WriteString(strconv.FormatInt(int64(int32(a)), 10))
			}
		case 'u':
			b.WriteString(strconv.FormatUint(a, 10))
		case 'x':
			b.WriteString(strconv.FormatUint(a, 16))
		case 'X':
			b.WriteString(strings.ToUpper(strconv.FormatUint(a, 16)))
		case 'c':
			b.WriteByte(byte(a))
		default:
			return "", fmt.Errorf("bad conversion %%%c", f[i])
		}
	}
	return b.String(), nil
}

func bpfALU64(op byte, off int16, dst, src uint64) (uint64, error) {
	switch op {
	case bpfOpADD:
		return dst + src, nil
	case bpfOpSUB:
		return dst - src, nil
	case bpfOpMUL:
		return dst * src, nil
	case bpfOpDIV:
		if src == 0 {
			return 0, nil // RFC 9669 §4.1: DIV by 0 yields 0
		}
		if off == 1 {
			if int64(dst) == math.MinInt64 && int64(src) == -1 {
				return uint64(1) << 63, nil
			}
			return uint64(int64(dst) / int64(src)), nil
		}
		return dst / src, nil
	case bpfOpMOD:
		if src == 0 {
			return dst, nil // RFC 9669 §4.1: MOD by 0 yields dst
		}
		if off == 1 {
			if int64(dst) == math.MinInt64 && int64(src) == -1 {
				return 0, nil
			}
			return uint64(int64(dst) % int64(src)), nil
		}
		return dst % src, nil
	case bpfOpOR:
		return dst | src, nil
	case bpfOpAND:
		return dst & src, nil
	case bpfOpLSH:
		return dst << (src & 63), nil
	case bpfOpRSH:
		return dst >> (src & 63), nil
	case bpfOpARSH:
		return uint64(int64(dst) >> (src & 63)), nil
	case bpfOpXOR:
		return dst ^ src, nil
	case bpfOpMOV:
		return src, nil
	case bpfOpNEG:
		return uint64(-int64(dst)), nil
	default:
		return 0, fmt.Errorf("unsupported ALU64 op %#02x", op)
	}
}

func bpfALU32(op byte, off int16, dst, src uint32) (uint32, error) {
	switch op {
	case bpfOpADD:
		return dst + src, nil
	case bpfOpSUB:
		return dst - src, nil
	case bpfOpMUL:
		return dst * src, nil
	case bpfOpDIV:
		if src == 0 {
			return 0, nil
		}
		if off == 1 {
			if int32(dst) == math.MinInt32 && int32(src) == -1 {
				return uint32(1) << 31, nil
			}
			return uint32(int32(dst) / int32(src)), nil
		}
		return dst / src, nil
	case bpfOpMOD:
		if src == 0 {
			return dst, nil
		}
		if off == 1 {
			if int32(dst) == math.MinInt32 && int32(src) == -1 {
				return 0, nil
			}
			return uint32(int32(dst) % int32(src)), nil
		}
		return dst % src, nil
	case bpfOpOR:
		return dst | src, nil
	case bpfOpAND:
		return dst & src, nil
	case bpfOpLSH:
		return dst << (src & 31), nil
	case bpfOpRSH:
		return dst >> (src & 31), nil
	case bpfOpARSH:
		return uint32(int32(dst) >> (src & 31)), nil
	case bpfOpXOR:
		return dst ^ src, nil
	case bpfOpMOV:
		return src, nil
	case bpfOpNEG:
		return uint32(-int32(dst)), nil
	default:
		return 0, fmt.Errorf("unsupported ALU32 op %#02x", op)
	}
}

func bpfCond(op byte, is32 bool, lhs, rhs uint64) bool {
	if is32 {
		lhs, rhs = uint64(uint32(lhs)), uint64(uint32(rhs))
		switch op {
		case bpfJmpJSGT:
			return int32(lhs) > int32(rhs)
		case bpfJmpJSGE:
			return int32(lhs) >= int32(rhs)
		case bpfJmpJSLT:
			return int32(lhs) < int32(rhs)
		case bpfJmpJSLE:
			return int32(lhs) <= int32(rhs)
		}
	}
	switch op {
	case bpfJmpJEQ:
		return lhs == rhs
	case bpfJmpJNE:
		return lhs != rhs
	case bpfJmpJGT:
		return lhs > rhs
	case bpfJmpJGE:
		return lhs >= rhs
	case bpfJmpJLT:
		return lhs < rhs
	case bpfJmpJLE:
		return lhs <= rhs
	case bpfJmpJSET:
		return lhs&rhs != 0
	case bpfJmpJSGT:
		return int64(lhs) > int64(rhs)
	case bpfJmpJSGE:
		return int64(lhs) >= int64(rhs)
	case bpfJmpJSLT:
		return int64(lhs) < int64(rhs)
	case bpfJmpJSLE:
		return int64(lhs) <= int64(rhs)
	}
	return false
}
