package backend

import (
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core"
)

// eBPF programs (std::bpf). A program's entry takes its context (the
// pointer the kernel passes in r1) as a value of one of std::bpf's context
// types, which names the program type; maps are parameterless functions
// of std::bpf's map types carrying `@[bpf_map(kind, maxEntries)]`; the
// kernel's helper functions are the operations of the native effect Bpf.
//
// Build lowers every map reference and every Bpf operation to a call of a
// runtime target (bpfRuntime*) whose static parameters (the map, a
// constant context offset, a trace_printk format) are part of its name,
// so they are constants by construction and no optimization can turn
// them into run-time values. The calls are opaque to the optimizer (they
// are impure and clobber the caller-saved registers, as a helper call
// clobbers r0–r5) and the encoder expands each into the verifier-friendly
// instruction sequence of encode_bpf_isa.go.

// BPFMapKind is a map's BPF_MAP_TYPE_*.
type BPFMapKind uint32

// The map types a program declares (include/uapi/linux/bpf.h).
const (
	BPFMapHash        BPFMapKind = 1
	BPFMapArray       BPFMapKind = 2
	BPFMapPerCPUHash  BPFMapKind = 5
	BPFMapPerCPUArray BPFMapKind = 6
	BPFMapLRUHash     BPFMapKind = 9
	BPFMapRingBuf     BPFMapKind = 27
)

var bpfMapKinds = map[string]BPFMapKind{
	"hash": BPFMapHash, "array": BPFMapArray, "percpu_hash": BPFMapPerCPUHash,
	"percpu_array": BPFMapPerCPUArray, "lru_hash": BPFMapLRUHash, "ringbuf": BPFMapRingBuf,
}

// BPFMap is one map a program declares, as the loader creates it.
type BPFMap struct {
	// Name is the declaration; Symbol its ELF and BTF name (BPFSymbol).
	Name, Symbol string
	Kind         BPFMapKind
	// Key and Value are the HILANG types of the keys and values ("Int",
	// "Nat"); a ring buffer has neither. Array keys are 32-bit ("Nat").
	Key, Value         string
	KeySize, ValueSize uint32
	MaxEntries         uint32
}

// BPFContext is a program type, named by its context's type.
type BPFContext uint8

// The program types.
const (
	BPFNoContext BPFContext = iota
	BPFXdp
	BPFSocket
	BPFKprobe
	BPFTracepoint
)

// bpfContextTypes maps std::bpf's context types to their program types.
var bpfContextTypes = map[string]BPFContext{
	"std::bpf::XdpMd": BPFXdp, "std::bpf::SkBuff": BPFSocket,
	"std::bpf::PtRegs": BPFKprobe, "std::bpf::TraceCtx": BPFTracepoint,
}

// BPFProgram is what the loader needs besides the code: the ELF section
// of the entry (the program type and its attach point), the license and
// the maps.
type BPFProgram struct {
	Section, License string
	Context          BPFContext
	Maps             []BPFMap
}

// BPFDefaultLicense is the license of a program without
// `@[license("…")]`: GPL-compatible, so the GPL-only helpers load.
const BPFDefaultLicense = "Dual MIT/GPL"

// BPFContextOf is the program type of a section name.
func BPFContextOf(section string) BPFContext {
	switch {
	case section == "xdp" || strings.HasPrefix(section, "xdp/") || section == "xdp.frags":
		return BPFXdp
	case section == "socket" || strings.HasPrefix(section, "socket/"):
		return BPFSocket
	case strings.HasPrefix(section, "kprobe/") || strings.HasPrefix(section, "kretprobe/"):
		return BPFKprobe
	case strings.HasPrefix(section, "tracepoint/") || strings.HasPrefix(section, "tp/"):
		return BPFTracepoint
	}
	return BPFNoContext
}

// BPFSymbol is the ELF and BTF name of a declaration: BTF names are C
// identifiers, so every other byte becomes '_'.
func BPFSymbol(name string) string {
	b := []byte(name)
	for i, c := range b {
		if !(c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || i > 0 && c >= '0' && c <= '9') {
			b[i] = '_'
		}
	}
	return string(b)
}

// The runtime targets of the Bpf operations. Static parameters follow the
// name after '$'.
const (
	bpfRuntimePrefix     = "hi_bpf_"
	bpfRuntimeMap        = "hi_bpf_map$"     // $decl; () → map
	bpfRuntimeLookup     = "hi_bpf_lookup"   // (map, key, default) → value
	bpfRuntimeUpdate     = "hi_bpf_update"   // (map, key, value, flags) → status
	bpfRuntimeDelete     = "hi_bpf_delete"   // (map, key) → status
	bpfRuntimeAdd        = "hi_bpf_add"      // (map, key, delta) → status
	bpfRuntimeRingbuf    = "hi_bpf_ringbuf"  // (map, value, flags) → status
	bpfRuntimeKtime      = "hi_bpf_ktime"    // () → ns
	bpfRuntimeCPU        = "hi_bpf_cpu"      // () → cpu
	bpfRuntimePidTgid    = "hi_bpf_pid_tgid" // () → tgid<<32 | pid
	bpfRuntimePrandom    = "hi_bpf_prandom"  // () → u32
	bpfRuntimeRedirect   = "hi_bpf_redirect" // (ifindex, flags) → action
	bpfRuntimeTracePrint = "hi_bpf_printk$"  // $hex(format); (a, b, c) → status
	bpfRuntimeCtxLoad    = "hi_bpf_ctx$"     // $offset$size; (ctx) → field
	bpfRuntimePacket     = "hi_bpf_packet$"  // $size; (ctx, offset) → value or −1
)

// bpfHelper* are the kernel helper function ids the expansions call.
const (
	bpfHelperMapLookup     = 1
	bpfHelperMapUpdate     = 2
	bpfHelperMapDelete     = 3
	bpfHelperKtimeGetNs    = 5
	bpfHelperTracePrintk   = 6
	bpfHelperPrandomU32    = 7
	bpfHelperSmpProcessor  = 8
	bpfHelperPidTgid       = 14
	bpfHelperRedirect      = 23
	bpfHelperSkbLoadBytes  = 26
	bpfHelperRingbufOutput = 130
)

// bpfMaxFormat is the longest trace_printk format, its NUL included.
const bpfMaxFormat = 64

// bpfOps are Bpf's operations: their declared types (checkNativeEffects)
// and the runtime targets of those without static parameters.
var bpfOps = map[string]struct {
	typ    string
	arity  int
	target string
}{
	"mapLookup":      {"(ω _:Int) -> (ω _:Int) -> (ω _:Int) -> Int", 3, bpfRuntimeLookup},
	"mapUpdate":      {"(ω _:Int) -> (ω _:Int) -> (ω _:Int) -> (ω _:Int) -> Int", 4, bpfRuntimeUpdate},
	"mapDelete":      {"(ω _:Int) -> (ω _:Int) -> Int", 2, bpfRuntimeDelete},
	"mapAdd":         {"(ω _:Int) -> (ω _:Int) -> (ω _:Int) -> Int", 3, bpfRuntimeAdd},
	"ringbufOutput":  {"(ω _:Int) -> (ω _:Int) -> (ω _:Int) -> Int", 3, bpfRuntimeRingbuf},
	"ktimeGetNs":     {"(ω _:Unit) -> Int", 1, bpfRuntimeKtime},
	"smpProcessorId": {"(ω _:Unit) -> Int", 1, bpfRuntimeCPU},
	"currentPidTgid": {"(ω _:Unit) -> Int", 1, bpfRuntimePidTgid},
	"prandomU32":     {"(ω _:Unit) -> Int", 1, bpfRuntimePrandom},
	"tracePrintk":    {"(ω _:String) -> (ω _:Int) -> (ω _:Int) -> (ω _:Int) -> Int", 4, ""},
	"redirect":       {"(ω _:Int) -> (ω _:Int) -> Int", 2, bpfRuntimeRedirect},
	"ctxLoad":        {"(ω _:Int) -> (ω _:Int) -> (ω _:Int) -> Int", 3, ""},
	"packetLoad":     {"(ω _:Int) -> (ω _:Int) -> (ω _:Int) -> Int", 3, ""},
}

// bpfEffectDeclared reports whether d declares std::bpf's Bpf.
func bpfEffectDeclared(d *core.Decl) bool {
	if d.Name != "Bpf" || len(d.Ops) != len(bpfOps) {
		return false
	}
	for _, op := range d.Ops {
		if op == nil || op.Type == nil || bpfOps[op.Name].typ != op.Type.String() {
			return false
		}
	}
	return true
}

// isBPFMapDecl reports a map declaration.
func isBPFMapDecl(d *core.Decl) bool { return d.HasAttr("bpf_map") }

// bpfWordType is the HILANG word type a map key or value is.
func bpfWordType(t *core.Term) (string, bool) {
	switch t = baseType(t); {
	case isCon(t, "Int", 0):
		return "Int", true
	case isCon(t, "Nat", 0):
		return "Nat", true
	}
	return "", false
}

// bpfMapTypeArgs splits a map type (`std::bpf::Map Int Nat`, or its
// monomorphized `std::bpf::Map%Int%Nat`) into its base name and type
// arguments.
func bpfMapTypeArgs(t *core.Term) (string, []*core.Term) {
	t = baseType(t)
	if t == nil || t.Kind != core.KCon {
		return "", nil
	}
	if len(t.Args) > 0 {
		return t.Name, t.Args
	}
	parts := strings.Split(t.Name, "%")
	args := make([]*core.Term, len(parts)-1)
	for i, p := range parts[1:] {
		args[i] = &core.Term{Kind: core.KCon, Name: p}
	}
	return parts[0], args
}

// bpfMapOf reads map declaration d.
// The registry admits bpf_map(kind, maxEntries) with a natural maxEntries.
func bpfMapOf(d *core.Decl) (BPFMap, error) {
	args, _ := d.Attr("bpf_map")
	fail := func(format string, a ...any) (BPFMap, error) {
		return BPFMap{}, fmt.Errorf("backend: map %s: "+format, append([]any{d.Name}, a...)...)
	}
	if len(d.Params) != 0 {
		return fail("a map declaration takes no parameters")
	}
	kind, ok := bpfMapKinds[args[0]]
	if !ok {
		return fail("unknown map kind %q (hash, lru_hash, percpu_hash, array, percpu_array, ringbuf)", args[0])
	}
	n, err := strconv.ParseUint(args[1], 0, 32)
	if err != nil || n == 0 {
		return fail("maxEntries %q is not a positive 32-bit number", args[1])
	}
	m := BPFMap{Name: d.Name, Symbol: BPFSymbol(d.Name), Kind: kind, MaxEntries: uint32(n)}
	base, targs := bpfMapTypeArgs(d.Result)
	switch kind {
	case BPFMapHash, BPFMapPerCPUHash, BPFMapLRUHash:
		if base != "std::bpf::Map" || len(targs) != 2 {
			return fail("a %s map has type std::bpf::Map k v", args[0])
		}
		key, okK := bpfWordType(targs[0])
		value, okV := bpfWordType(targs[1])
		if !okK || !okV {
			return fail("keys and values are Int or Nat")
		}
		m.Key, m.Value, m.KeySize, m.ValueSize = key, value, 8, 8
	case BPFMapArray, BPFMapPerCPUArray:
		if base != "std::bpf::ArrayMap" || len(targs) != 1 {
			return fail("an %s map has type std::bpf::ArrayMap v", args[0])
		}
		value, okV := bpfWordType(targs[0])
		if !okV {
			return fail("values are Int or Nat")
		}
		m.Key, m.Value, m.KeySize, m.ValueSize = "Nat", value, 4, 8
	case BPFMapRingBuf:
		if base != "std::bpf::RingBuf" || len(targs) != 0 {
			return fail("a ring buffer has type std::bpf::RingBuf")
		}
		if n < 4096 || n&(n-1) != 0 {
			return fail("a ring buffer's size is a power of two of at least 4096 bytes, not %d", n)
		}
	}
	return m, nil
}

// bpfIsContext reports whether t, an entry parameter's type without its
// refinements, is one of std::bpf's context types.
func bpfIsContext(t *core.Term) bool {
	return t != nil && t.Kind == core.KCon && len(t.Args) == 0 && bpfContextTypes[t.Name] != BPFNoContext
}

// bpfProgramOf collects the eBPF program description of a module whose
// compiled functions are funcs: its maps (sorted by name) and, from the
// entry, its section and license. Other targets have neither maps nor
// program types.
func bpfProgramOf(funcs []*core.Decl, entry *core.Decl, shape EntryShape, target Target) (*BPFProgram, error) {
	var maps []BPFMap
	for _, d := range funcs {
		if !isBPFMapDecl(d) {
			continue
		}
		if target != BPF {
			return nil, fmt.Errorf("backend: map %s: maps exist only in eBPF programs (bpfel-unknown-none), not on %s", d.Name, target)
		}
		m, err := bpfMapOf(d)
		if err != nil {
			return nil, err
		}
		maps = append(maps, m)
	}
	if target != BPF {
		return nil, nil
	}
	sort.Slice(maps, func(i, j int) bool { return maps[i].Name < maps[j].Name })
	for i := 1; i < len(maps); i++ {
		if maps[i].Symbol == maps[i-1].Symbol {
			return nil, fmt.Errorf("backend: maps %s and %s have the same symbol %s", maps[i-1].Name, maps[i].Name, maps[i].Symbol)
		}
	}
	p := &BPFProgram{License: BPFDefaultLicense, Maps: maps}
	// The registry admits one license and one section value, each a
	// non-empty string without control characters.
	if args, ok := entry.Attr("license"); ok {
		p.License = args[0]
	}
	section, hasSection := entry.Attr("section")
	if shape.Context == "" {
		if hasSection {
			return nil, fmt.Errorf("backend: entry %s: a program in section %q takes its context (a std::bpf context type) as its parameter", entry.Name, section[0])
		}
		return p, nil
	}
	p.Context = bpfContextTypes[shape.Context]
	switch {
	case hasSection:
		p.Section = section[0]
	case p.Context == BPFXdp:
		p.Section = "xdp"
	case p.Context == BPFSocket:
		p.Section = "socket"
	default:
		return nil, fmt.Errorf("backend: entry %s: a %s program names its attach point: @[section(\"%s/…\")]", entry.Name, shape.Context,
			map[BPFContext]string{BPFKprobe: "kprobe", BPFTracepoint: "tracepoint"}[p.Context])
	}
	if got := BPFContextOf(p.Section); got != p.Context {
		return nil, fmt.Errorf("backend: entry %s: section %q is not a program taking %s", entry.Name, p.Section, shape.Context)
	}
	return p, nil
}

// bpfContextArgs loads the context the kernel passes in r1 for an entry
// that takes one, as the entry wrapper's parameter.
func (b *builder) bpfContextArgs(shape EntryShape) []Value {
	if shape.Context == "" {
		return nil
	}
	b.fn.Params = []Class{ClassInt}
	ctx := b.newVReg()
	b.emit(OpLoadParam, ctx, Value{}, immediate(0))
	return []Value{ctx}
}

// bpfMapFunction is the function of map declaration d: its value is the
// map, which the loader patches into the code.
func bpfMapFunction(d *core.Decl, name string, facts Facts) (*Function, bool) {
	if !isBPFMapDecl(d) {
		return nil, false
	}
	b := newBuilder(name, nil, facts)
	m := b.newVReg()
	b.emitCall(m, bpfRuntimeMap+d.Name, nil)
	b.current().Term = Term{Kind: TermReturn, Value: m}
	return b.fn, true
}

// lowerBpf lowers a perform of a Bpf operation; lower lowers a subterm.
func (b *builder) lowerBpf(t *core.Term, lower func(*core.Term) (Value, error)) (Value, error) {
	op := core.OperationName(t.Name)
	sig, ok := bpfOps[op]
	switch {
	case !ok:
		return Value{}, fmt.Errorf("backend: Bpf has no operation %s", op)
	case len(t.Args) != sig.arity:
		return Value{}, fmt.Errorf("backend: Bpf.%s takes %d arguments", op, sig.arity)
	case b.target != BPF:
		return Value{}, fmt.Errorf("backend: Bpf.%s: std::bpf's helpers exist only in eBPF programs (bpfel-unknown-none), not on %s", op, b.target)
	}
	rest := t.Args
	target := sig.target
	if op == "tracePrintk" {
		format := t.Args[0]
		if format == nil || format.Kind != core.KLit || format.Name != "string" {
			return Value{}, fmt.Errorf("backend: Bpf.tracePrintk's format is a string literal")
		}
		if err := checkPrintkFormat(format.Text); err != nil {
			return Value{}, err
		}
		target, rest = bpfRuntimeTracePrint+hex.EncodeToString([]byte(format.Text)), t.Args[1:]
	}
	args := make([]Value, 0, len(rest))
	for _, a := range rest {
		v, err := lower(a)
		if err != nil {
			return Value{}, err
		}
		args = append(args, v)
	}
	switch op {
	case "ktimeGetNs", "smpProcessorId", "currentPidTgid", "prandomU32":
		args = nil // the unit argument
	case "ctxLoad":
		off, size := args[1], args[2]
		if off.Kind != Immediate || size.Kind != Immediate {
			return Value{}, fmt.Errorf("backend: Bpf.ctxLoad's offset and size are constants")
		}
		if err := checkCtxAccess(BPFNoContext, off.Imm, size.Imm); err != nil {
			return Value{}, err
		}
		target, args = fmt.Sprintf("%s%d$%d", bpfRuntimeCtxLoad, off.Imm, size.Imm), args[:1]
	case "packetLoad":
		size := args[2]
		if size.Kind != Immediate || size.Imm != 1 && size.Imm != 2 && size.Imm != 4 {
			return Value{}, fmt.Errorf("backend: Bpf.packetLoad reads a constant 1, 2 or 4 bytes")
		}
		target, args = fmt.Sprintf("%s%d", bpfRuntimePacket, size.Imm), args[:2]
	}
	dst := b.newVReg()
	b.emitCall(dst, target, args)
	return dst, nil
}

// checkPrintkFormat admits the formats bpf_trace_printk prints from
// word arguments: at most three conversions %d %i %u %x %X %c with an
// optional l or ll, and %%; the format and its NUL fit bpfMaxFormat.
func checkPrintkFormat(f string) error {
	if len(f)+1 > bpfMaxFormat {
		return fmt.Errorf("backend: Bpf.tracePrintk's format is %d bytes; at most %d", len(f), bpfMaxFormat-1)
	}
	if strings.IndexByte(f, 0) >= 0 {
		return fmt.Errorf("backend: Bpf.tracePrintk's format holds a NUL byte")
	}
	n := 0
	for i := 0; i < len(f); i++ {
		if f[i] != '%' {
			continue
		}
		i++
		if i < len(f) && f[i] == '%' {
			continue
		}
		for k := 0; k < 2 && i < len(f) && f[i] == 'l'; k++ {
			i++
		}
		if i >= len(f) || !strings.ContainsRune("diuxXc", rune(f[i])) {
			return fmt.Errorf("backend: Bpf.tracePrintk's format %q: only %%d %%i %%u %%x %%X %%c (with l or ll) and %%%% print words", f)
		}
		n++
	}
	if n > 3 {
		return fmt.Errorf("backend: Bpf.tracePrintk's format %q has %d conversions; at most 3", f, n)
	}
	return nil
}

// bpfCtxFields are the readable context fields of the program types with
// a fixed context: offset → size. A tracepoint's record has the layout
// of its format file, so any aligned 1-, 2-, 4- or 8-byte field is read.
var bpfCtxFields = map[BPFContext]map[uint64]uint64{
	// struct xdp_md: ingress_ifindex, rx_queue_index, egress_ifindex
	// (data, data_end and data_meta are packet pointers: packetLoad).
	BPFXdp: {12: 4, 16: 4, 20: 4},
	// struct __sk_buff: len, pkt_type, mark, queue_mapping, protocol,
	// vlan_present, vlan_tci, vlan_proto, priority, ingress_ifindex,
	// ifindex, tc_index, cb[0..4], hash.
	BPFSocket: {0: 4, 4: 4, 8: 4, 12: 4, 16: 4, 20: 4, 24: 4, 28: 4, 32: 4, 36: 4, 40: 4, 44: 4,
		48: 4, 52: 4, 56: 4, 60: 4, 64: 4, 68: 4},
}

// bpfPtRegsSize is the size of x86-64 struct pt_regs, a kprobe's context.
const bpfPtRegsSize = 168

// checkCtxAccess admits a read of size bytes at off of a context of
// program type c (BPFNoContext: any program type).
func checkCtxAccess(c BPFContext, off, size uint64) error {
	if size != 1 && size != 2 && size != 4 && size != 8 || off%size != 0 || off >= 1<<16 {
		return fmt.Errorf("backend: Bpf.ctxLoad reads an aligned field of 1, 2, 4 or 8 bytes, not %d bytes at %d", size, off)
	}
	switch c {
	case BPFXdp, BPFSocket:
		if bpfCtxFields[c][off] != size {
			return fmt.Errorf("backend: Bpf.ctxLoad: %s's context has no %d-byte field at %d", bpfContextNames[c], size, off)
		}
	case BPFKprobe:
		if size != 8 || off+size > bpfPtRegsSize {
			return fmt.Errorf("backend: Bpf.ctxLoad: a kprobe's context (pt_regs) has no %d-byte field at %d", size, off)
		}
	case BPFNoContext:
	}
	return nil
}

var bpfContextNames = map[BPFContext]string{BPFXdp: "an XDP program", BPFSocket: "a socket filter", BPFKprobe: "a kprobe", BPFTracepoint: "a tracepoint"}

// bpfRuntimeExternals declares the runtime targets m's functions call
// (their arity is their argument count; each returns a word).
func bpfRuntimeExternals(m *Module) {
	for fi := range m.Functions {
		for bi := range m.Functions[fi].Blocks {
			for _, inst := range m.Functions[fi].Blocks[bi].Insts {
				if inst.Op != OpCall || !strings.HasPrefix(inst.Target, bpfRuntimePrefix) {
					continue
				}
				if m.External == nil {
					m.External = map[string]Signature{}
				}
				params := make([]Class, len(inst.Args))
				for i := range params {
					params[i] = ClassInt
				}
				m.External[inst.Target] = Signature{Params: params, Result: ClassInt}
			}
		}
	}
}
