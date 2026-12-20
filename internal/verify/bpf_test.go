package verify

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/compiler"
)

// bpfBuildFixture compiles testdata/bpf/name for eBPF.
func bpfBuildFixture(t *testing.T, name string) []byte {
	t.Helper()
	path := filepath.Join("..", "..", "testdata", "bpf", name)
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	p := Program{Path: path, Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
	obj, err := p.Build("bpfel-unknown-none", nil)
	if err != nil {
		t.Fatalf("build %s: %v", name, err)
	}
	return obj
}

// bpfCheckObjectLayout checks the sections libbpf reads: the program's
// section, .text, .maps with one global object per map, the license,
// .BTF and .BTF.ext, and relocations only as SHT_REL.
func bpfCheckObjectLayout(t *testing.T, obj []byte, section string, maps []string) {
	t.Helper()
	f, err := elf.NewFile(bytes.NewReader(obj))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{section, ".maps", "license", ".BTF", ".BTF.ext", ".symtab"} {
		if f.Section(name) == nil {
			t.Errorf("no section %s", name)
		}
	}
	if s := f.Section(section); s != nil && s.Flags&elf.SHF_EXECINSTR == 0 {
		t.Errorf("section %s is not executable", section)
	}
	for _, s := range f.Sections {
		if s.Type == elf.SHT_RELA {
			t.Errorf("%s: libbpf reads only SHT_REL", s.Name)
		}
	}
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range maps {
		i := slices.IndexFunc(syms, func(s elf.Symbol) bool { return s.Name == m })
		if i < 0 || elf.ST_TYPE(syms[i].Info) != elf.STT_OBJECT || elf.ST_BIND(syms[i].Info) != elf.STB_GLOBAL ||
			f.Sections[syms[i].Section].Name != ".maps" {
			t.Errorf("map %s has no global object symbol in .maps", m)
		}
	}
}

// bpfEthernet builds an Ethernet frame: an IPv4 header with protocol and
// source address for ethertype 0x0800, else a payload of 28 bytes.
func bpfEthernet(ethertype uint16, proto byte, source uint32) []byte {
	frame := make([]byte, 14+20+8)
	binary.BigEndian.PutUint16(frame[12:], ethertype)
	if ethertype == 0x0800 {
		frame[14] = 0x45
		frame[14+8] = 64
		frame[14+9] = proto
		binary.BigEndian.PutUint32(frame[14+12:], source)
	}
	return frame
}

// The XDP fixture counts frames per IPv4 protocol in a per-CPU array and
// per source in a hash map, passes them, and drops runts.
func TestBPFXDPCounterFixture(t *testing.T) {
	t.Parallel()
	obj := bpfBuildFixture(t, "xdp_counter.hi")
	bpfCheckObjectLayout(t, obj, "xdp", []string{"protocols", "sources"})
	o, err := LoadBPFObject(obj)
	if err != nil {
		t.Fatal(err)
	}
	if o.Section != "xdp" || o.Context != backend.BPFXdp || o.License != backend.BPFDefaultLicense {
		t.Fatalf("program %q (%d), license %q", o.Section, o.Context, o.License)
	}
	protocols, sources := o.Map("protocols"), o.Map("sources")
	if protocols == nil || protocols.Type != BPFMapPerCPUArray || protocols.KeySize != 4 || protocols.ValueSize != 8 || protocols.MaxEntries != 257 {
		t.Fatalf("protocols map %+v", protocols)
	}
	if sources == nil || sources.Type != BPFMapHash || sources.KeySize != 8 || sources.ValueSize != 8 || sources.MaxEntries != 1024 {
		t.Fatalf("sources map %+v", sources)
	}
	if len(o.Lines) == 0 || !strings.HasSuffix(o.Lines[0].File, "xdp_counter.hi") {
		t.Fatalf("line_info %v", o.Lines)
	}
	const tcp, udp = 6, 17
	runs := []struct {
		frame []byte
		cpu   uint32
		want  uint64
	}{
		{bpfEthernet(0x0800, tcp, 0x0a000001), 0, 2},
		{bpfEthernet(0x0800, udp, 0x0a000002), 1, 2},
		{bpfEthernet(0x0800, tcp, 0x0a000001), 2, 2},
		{bpfEthernet(0x0806, 0, 0), 0, 2},
		{make([]byte, 10), 3, 1},                          // a runt: XDP_DROP
		{bpfEthernet(0x0800, tcp, 0x0a000003)[:20], 0, 1}, // a truncated IPv4 header: dropped, counted nowhere
	}
	for i, r := range runs {
		res, err := o.Run(BPFRun{Packet: r.frame, CPU: r.cpu})
		if err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
		if res.Return != r.want {
			t.Fatalf("run %d: action %d, want %d", i, res.Return, r.want)
		}
	}
	for key, want := range map[uint64]uint64{tcp: 2, udp: 1, 256: 1, 0: 0} {
		if got, ok := protocols.LookupWord(key); !ok || got != want {
			t.Errorf("protocols[%d] = %d (%v), want %d", key, got, ok, want)
		}
	}
	if v, ok := protocols.LookupCPU(2, protocols.Key(tcp)); !ok || binary.LittleEndian.Uint64(v) != 1 {
		t.Errorf("CPU 2's protocols[tcp] = %v", v)
	}
	for key, want := range map[uint64]uint64{0x0a000001: 2, 0x0a000002: 1} {
		if got, ok := sources.LookupWord(key); !ok || got != want {
			t.Errorf("sources[%#x] = %d (%v), want %d", key, got, ok, want)
		}
	}
	if sources.Len() != 2 {
		t.Errorf("sources holds %d keys, want 2", sources.Len())
	}
}

// The kprobe fixture counts calls per process, submits each call's time
// to a ring buffer and traces the first argument.
func TestBPFKprobeCounterFixture(t *testing.T) {
	t.Parallel()
	obj := bpfBuildFixture(t, "kprobe_counter.hi")
	bpfCheckObjectLayout(t, obj, "kprobe/do_unlinkat", []string{"calls", "events"})
	o, err := LoadBPFObject(obj)
	if err != nil {
		t.Fatal(err)
	}
	if o.Context != backend.BPFKprobe || o.License != "GPL" {
		t.Fatalf("program %q (%d), license %q", o.Section, o.Context, o.License)
	}
	calls, events := o.Map("calls"), o.Map("events")
	if calls == nil || calls.Type != BPFMapHash || events == nil || events.Type != BPFMapRingBuf || events.MaxEntries != 4096 {
		t.Fatalf("maps %+v %+v", calls, events)
	}
	var trace []string
	for i, pid := range []uint64{100, 200, 100} {
		var regs [21]uint64
		regs[112/8] = ^uint64(99) // rdi: AT_FDCWD (−100)
		res, err := o.Run(BPFRun{Regs: regs, PidTgid: pid<<32 | (pid + 1), Time: uint64(1000 * (i + 1))})
		if err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
		if res.Return != 0 {
			t.Fatalf("run %d returned %d", i, res.Return)
		}
		trace = append(trace, res.Trace...)
	}
	for pid, want := range map[uint64]uint64{100: 2, 200: 1} {
		if got, ok := calls.LookupWord(pid); !ok || got != want {
			t.Errorf("calls[%d] = %d (%v), want %d", pid, got, ok, want)
		}
	}
	records := events.Records()
	if len(records) != 3 {
		t.Fatalf("%d ring buffer records, want 3", len(records))
	}
	for i, r := range records {
		if len(r) != 8 || binary.LittleEndian.Uint64(r) != uint64(1000*(i+1)) {
			t.Errorf("record %d = %x, want the time %d", i, r, 1000*(i+1))
		}
	}
	want := []string{"unlinkat dfd=-100 pid=100", "unlinkat dfd=-100 pid=200", "unlinkat dfd=-100 pid=100"}
	if !slices.Equal(trace, want) {
		t.Errorf("trace %q, want %q", trace, want)
	}
}

// The hash fixture copies each frame's first 16 bytes into a scratch
// array on its stack (a byte past the frame's end reads 255), counts the
// frame in the bucket of their FNV-1a hash, and drops it when one low
// nibble occurs in 8 of them or more, by a histogram on its stack indexed
// by the bytes. Its golden run (the zeroed context and empty packet of
// the cross suite) passes, the VM accepts its stack accesses, those at
// offsets the packet decides included, on every frame, and the actions
// and bucket counts are the frames'.
func TestBPFXDPHashFixture(t *testing.T) {
	t.Parallel()
	path := filepath.Join("..", "..", "testdata", "bpf", "xdp_hash.hi")
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	p := Program{Path: path, Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
	if c := p.crossBPFOnly([]string{bpfTriple}, nil); c.Status != "pass" {
		t.Fatalf("golden run: %s: %s", c.Status, c.Detail)
	}
	obj := bpfBuildFixture(t, "xdp_hash.hi")
	bpfCheckObjectLayout(t, obj, "xdp", []string{"buckets"})
	o, err := LoadBPFObject(obj)
	if err != nil {
		t.Fatal(err)
	}
	buckets := o.Map("buckets")
	if buckets == nil || buckets.Type != BPFMapArray || buckets.ValueSize != 8 || buckets.MaxEntries != 64 {
		t.Fatalf("buckets map %+v", buckets)
	}
	// expect is a frame's bucket and action.
	expect := func(frame []byte) (bucket, action uint64) {
		h := uint64(2166136261)
		var hist [16]int
		for i := range 16 {
			b := uint64(255)
			if i < len(frame) {
				b = uint64(frame[i])
			}
			h = (h ^ b) * 16777619 & 0xffffffff
			hist[b&15]++
		}
		if slices.Max(hist[:]) >= 8 {
			return h & 63, 1 // XDP_DROP
		}
		return h & 63, 2 // XDP_PASS
	}
	frames := [][]byte{
		bpfEthernet(0x0800, 6, 0x0a000001), []byte("0123456789abcdefghij"), bpfEthernet(0x0806, 0, 0),
		[]byte("0123456789abcdefghij"), make([]byte, 9), nil, []byte("\x10\x21\x32\x43\x54\x65\x76\x87\x98\xa9\xba\xcb\xdc\xed\xfe\x0f"),
	}
	want := map[uint64]uint64{}
	actions := map[uint64]int{}
	for i, frame := range frames {
		res, err := o.Run(BPFRun{Packet: frame})
		if err != nil {
			t.Fatalf("frame %d: %v", i, err)
		}
		bucket, action := expect(frame)
		if res.Return != action {
			t.Fatalf("frame %d: action %d, want %d", i, res.Return, action)
		}
		want[bucket]++
		actions[action]++
	}
	if actions[1] == 0 || actions[2] == 0 {
		t.Fatalf("actions %v: the frames should both pass and drop", actions)
	}
	for bucket := range uint64(64) {
		if got, _ := buckets.LookupWord(bucket); got != want[bucket] {
			t.Errorf("buckets[%d] = %d, want %d", bucket, got, want[bucket])
		}
	}
}

// The mix fixture keeps mix a call: it receives the address of main's
// buffer and indexes it, and a histogram on its own stack, at run-time
// indices. Its golden run (an empty packet: every byte reads 255) fails
// a bounds check inside mix, which ends the program with status 70
// through main; the VM accepts the stack accesses through the passed
// address, and each frame's outcome is the model's: 70 when one of its
// first 16 bytes (255 past its end) is 240 or more, else pass on an odd
// mix, drop on an even one.
func TestBPFXDPMixFixture(t *testing.T) {
	t.Parallel()
	path := filepath.Join("..", "..", "testdata", "bpf", "xdp_mix.hi")
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	p := Program{Path: path, Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
	if c := p.crossBPFOnly([]string{bpfTriple}, nil); c.Status != "pass" {
		t.Fatalf("golden run: %s: %s", c.Status, c.Detail)
	}
	obj := bpfBuildFixture(t, "xdp_mix.hi")
	o, err := LoadBPFObject(obj)
	if err != nil {
		t.Fatal(err)
	}
	if len(o.Funcs) != 2 {
		t.Fatalf("functions %v, want main and its call of mix", o.Funcs)
	}
	expect := func(frame []byte) uint64 {
		var a [16]int64
		for i := range a {
			a[i] = 255
			if i < len(frame) {
				a[i] = int64(frame[i])
			}
			if a[i] >= 240 {
				return 70
			}
		}
		var hist [16]int64
		for _, x := range a {
			hist[x&15]++
		}
		mix := func(s int64) int64 {
			for _, x := range a {
				y, z := a[x>>4+x>>7], hist[x&15]
				s = (s*31 + x*y) ^ (z*17 + s>>7)
			}
			return s
		}
		m, all := mix(1), int64(0)
		for range 6 {
			all ^= m
			m = mix(m & 7)
		}
		if all&1 == 1 {
			return 2 // XDP_PASS
		}
		return 1 // XDP_DROP
	}
	frames := [][]byte{nil, make([]byte, 9), bpfEthernet(0x0800, 6, 0x0a000001), []byte("0123456789abcdefghij"),
		[]byte("\x10\x21\x32\x43\x54\x65\x76\x87\x98\xa9\xba\xcb\xdc\xed\x0e\x0f"), []byte("\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\xf5")}
	outcomes := map[uint64]int{}
	for i, frame := range frames {
		res, err := o.Run(BPFRun{Packet: frame})
		if err != nil {
			t.Fatalf("frame %d: %v", i, err)
		}
		if want := expect(frame); res.Return != want {
			t.Fatalf("frame %d: returned %d, want %d", i, res.Return, want)
		}
		outcomes[res.Return]++
	}
	if outcomes[70] == 0 || outcomes[1]+outcomes[2] == 0 {
		t.Fatalf("outcomes %v: the frames should both trap and finish", outcomes)
	}
}

// bpfAsm assembles instructions for the VM tests.
type bpfAsm []bpfInsn

func (a *bpfAsm) add(op, dst, src byte, off int16, imm int32) *bpfAsm {
	*a = append(*a, bpfInsn{op: op, dst: dst, src: src, off: off, imm: imm})
	return a
}

// bpfTestObject is a loaded program of context ctx with maps.
func bpfTestObject(ctx backend.BPFContext, license string, insns bpfAsm, maps ...*BPFMap) *BPFObject {
	for _, m := range maps {
		m.init()
	}
	return &BPFObject{Context: ctx, License: license, Maps: maps, insns: insns}
}

// The VM enforces the verifier's data-flow rules on the path it runs and
// the static verifier its structural rules: each program here is one the
// kernel rejects.
func TestBPFVMRejectsWhatTheVerifierRejects(t *testing.T) {
	t.Parallel()
	const (
		ldxdw = bpfClsLDX | bpfSizeDW | bpfModeMEM
		ldxb  = bpfClsLDX | bpfSizeB | bpfModeMEM
		ldxw  = bpfClsLDX | bpfSizeW | bpfModeMEM
		stdw  = bpfClsST | bpfSizeDW | bpfModeMEM
		mov   = bpfClsALU64 | bpfOpMOV | bpfSrcK
		movx  = bpfClsALU64 | bpfOpMOV | bpfSrcX
		addk  = bpfClsALU64 | bpfOpADD | bpfSrcK
		xorx  = bpfClsALU64 | bpfOpXOR | bpfSrcX
		call  = bpfClsJMP | bpfJmpCALL
		exit  = bpfClsJMP | bpfJmpEXIT
		lddw  = bpfClsLD | bpfSizeDW | bpfModeIMM
		jeq   = bpfClsJMP | bpfJmpJEQ | bpfSrcK
		jgtx  = bpfClsJMP | bpfJmpJGT | bpfSrcX
	)
	hash := func() *BPFMap {
		return &BPFMap{Name: "m", Type: BPFMapHash, KeySize: 8, ValueSize: 8, MaxEntries: 4}
	}
	lookup := func(a *bpfAsm) *bpfAsm { // r0 = lookup(m, 0)
		return a.add(lddw, 1, bpfPseudoMapFD, 0, 0).add(0, 0, 0, 0, 0).
			add(stdw, 10, 0, -8, 0).add(movx, 2, 10, 0, 0).add(addk, 2, 0, 0, -8).add(call, 0, 0, 0, 1)
	}
	tests := []struct {
		name string
		obj  func() *BPFObject
		want string
	}{
		{"map value used before its null check", func() *BPFObject {
			var a bpfAsm
			lookup(&a).add(ldxdw, 0, 0, 0, 0).add(exit, 0, 0, 0, 0)
			return bpfTestObject(backend.BPFXdp, "GPL", a, hash())
		}, "map_value_or_null"},
		{"packet read before the data_end check", func() *BPFObject {
			var a bpfAsm
			a.add(ldxw, 2, 1, 0, 0).add(ldxb, 0, 2, 0, 0).add(exit, 0, 0, 0, 0)
			return bpfTestObject(backend.BPFXdp, "GPL", a)
		}, "not proven"},
		{"packet read past the checked range", func() *BPFObject {
			var a bpfAsm
			a.add(ldxw, 2, 1, 0, 0).add(ldxw, 3, 1, 4, 0).add(movx, 4, 2, 0, 0).add(addk, 4, 0, 0, 1).
				add(mov, 0, 0, 0, 1).add(jgtx, 4, 3, 2, 0).add(ldxb, 0, 2, 1, 0).add(exit, 0, 0, 0, 0).add(exit, 0, 0, 0, 0)
			return bpfTestObject(backend.BPFXdp, "GPL", a)
		}, "not proven"},
		{"xor on the context", func() *BPFObject {
			var a bpfAsm
			a.add(movx, 2, 1, 0, 0).add(xorx, 1, 2, 0, 0).add(mov, 0, 0, 0, 0).add(exit, 0, 0, 0, 0)
			return bpfTestObject(backend.BPFXdp, "GPL", a)
		}, "prohibited"},
		{"an uninitialized register", func() *BPFObject {
			var a bpfAsm
			a.add(movx, 0, 6, 0, 0).add(exit, 0, 0, 0, 0)
			return bpfTestObject(backend.BPFXdp, "GPL", a)
		}, "!read_ok"},
		{"argument registers after a helper call", func() *BPFObject {
			var a bpfAsm
			a.add(call, 0, 0, 0, 5).add(movx, 0, 1, 0, 0).add(exit, 0, 0, 0, 0)
			return bpfTestObject(backend.BPFXdp, "GPL", a)
		}, "!read_ok"},
		{"a key on uninitialized stack", func() *BPFObject {
			var a bpfAsm
			a.add(lddw, 1, bpfPseudoMapFD, 0, 0).add(0, 0, 0, 0, 0).add(movx, 2, 10, 0, 0).add(addk, 2, 0, 0, -8).
				add(call, 0, 0, 0, 1).add(mov, 0, 0, 0, 0).add(exit, 0, 0, 0, 0)
			return bpfTestObject(backend.BPFXdp, "GPL", a, hash())
		}, "invalid read from stack"},
		{"a pointer stored into a map value", func() *BPFObject {
			var a bpfAsm
			lookup(&a).add(jeq, 0, 0, 1, 0).add(bpfClsSTX|bpfSizeDW|bpfModeMEM, 0, 10, 0, 0).add(mov, 0, 0, 0, 0).add(exit, 0, 0, 0, 0)
			m := hash()
			o := bpfTestObject(backend.BPFXdp, "GPL", a, m)
			if err := m.Update(make([]byte, 8), make([]byte, 8), 0); err != nil {
				panic(err)
			}
			return o
		}, "leaks addr"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			o := tc.obj()
			err := verifyBPF(o.insns, o.env())
			if err == nil {
				_, err = o.Run(BPFRun{Packet: make([]byte, 64)})
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want an error mentioning %q", err, tc.want)
			}
		})
	}
	static := []struct {
		name string
		obj  *BPFObject
		want string
	}{
		{"bpf_redirect in a kprobe", bpfTestObject(backend.BPFKprobe, "GPL",
			bpfAsm{{op: mov, dst: 1}, {op: mov, dst: 2}, {op: call, imm: 23}, {op: exit}}), "not available"},
		{"trace_printk without a GPL-compatible license", bpfTestObject(backend.BPFKprobe, "MIT",
			bpfAsm{{op: call, imm: 6}, {op: exit}}), "GPL-only"},
		{"an unreachable instruction", bpfTestObject(backend.BPFXdp, "GPL",
			bpfAsm{{op: mov}, {op: exit}, {op: mov}, {op: exit}}), "unreachable insn 2"},
		{"a load of a map the program does not have", bpfTestObject(backend.BPFXdp, "GPL",
			bpfAsm{{op: lddw, src: bpfPseudoMapFD, imm: 3}, {}, {op: mov}, {op: exit}}), "lddw of map 3"},
	}
	for _, tc := range static {
		t.Run(tc.name, func(t *testing.T) {
			if err := verifyBPF(tc.obj.insns, tc.obj.env()); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want an error mentioning %q", err, tc.want)
			}
		})
	}
}

// A stack pointer at a variable offset reaches memory as the verifier
// admits it: only with a bounded offset, aligned, and where every byte of
// its range is initialized; a pointer is never stored through it. Mostly
// r2 = r10 + 8·(ingress_ifindex & 3), so a doubleword access at r2 − 40
// may reach any of the four words from r10 − 40 to r10 − 16.
func TestBPFVMVariableStackOffsets(t *testing.T) {
	t.Parallel()
	const (
		ldxdw = bpfClsLDX | bpfSizeDW | bpfModeMEM
		ldxw  = bpfClsLDX | bpfSizeW | bpfModeMEM
		stdw  = bpfClsST | bpfSizeDW | bpfModeMEM
		stxdw = bpfClsSTX | bpfSizeDW | bpfModeMEM
		andk  = bpfClsALU64 | bpfOpAND | bpfSrcK
		lshk  = bpfClsALU64 | bpfOpLSH | bpfSrcK
		addx  = bpfClsALU64 | bpfOpADD | bpfSrcX
		jgtk  = bpfClsJMP | bpfJmpJGT | bpfSrcK
		mov   = bpfClsALU64 | bpfOpMOV | bpfSrcK
		exit  = bpfClsJMP | bpfJmpEXIT
	)
	// prog reads ingress_ifindex into r2, then runs bound (bounding and
	// scaling r2), initializes the words at the offsets init and
	// accesses memory through r2 + r10 at −40.
	prog := func(bound bpfAsm, init []int16, access bpfInsn) *BPFObject {
		a := bpfAsm{{op: ldxw, dst: 2, src: 1, off: 12}}
		a = append(a, bound...)
		a.add(addx, 2, 10, 0, 0)
		for _, off := range init {
			a.add(stdw, 10, 0, off, int32(off))
		}
		a = append(a, access)
		a.add(mov, 0, 0, 0, 2).add(exit, 0, 0, 0, 0)
		return bpfTestObject(backend.BPFXdp, "GPL", a)
	}
	masked := bpfAsm{{op: andk, dst: 2, imm: 3}, {op: lshk, dst: 2, imm: 3}}
	all := []int16{-40, -32, -24, -16}
	run := func(o *BPFObject, ifindex uint32) error {
		if err := verifyBPF(o.insns, o.env()); err != nil {
			return err
		}
		_, err := o.Run(BPFRun{IngressIfindex: ifindex})
		return err
	}
	accepted := []struct {
		name string
		obj  *BPFObject
	}{
		{"a read of an initialized range", prog(masked, all, bpfInsn{op: ldxdw, dst: 3, src: 2, off: -40})},
		{"a write over an initialized range", prog(masked, all, bpfInsn{op: stdw, dst: 2, off: -40, imm: 7})},
		{"an offset bounded by a comparison", prog(bpfAsm{{op: jgtk, dst: 2, off: 7, imm: 3}, {op: lshk, dst: 2, imm: 3}}, all,
			bpfInsn{op: ldxdw, dst: 3, src: 2, off: -40})},
	}
	for _, tc := range accepted {
		t.Run(tc.name, func(t *testing.T) {
			for ifindex := range uint32(4) {
				if err := run(tc.obj, ifindex); err != nil {
					t.Fatalf("ifindex %d: %v", ifindex, err)
				}
			}
		})
	}
	rejected := []struct {
		name string
		obj  *BPFObject
		want string
	}{
		{"a read whose range holds an uninitialized word", prog(masked, all[:3], bpfInsn{op: ldxdw, dst: 3, src: 2, off: -40}), "uninitialized"},
		{"a write whose range holds an uninitialized word", prog(masked, all[1:], bpfInsn{op: stdw, dst: 2, off: -40, imm: 7}), "uninitialized"},
		{"an unbounded offset", prog(bpfAsm{{op: lshk, dst: 2, imm: 3}}, all, bpfInsn{op: ldxdw, dst: 3, src: 2, off: -40}), "variable-offset"},
		{"an offset past the stack's top", prog(masked, all, bpfInsn{op: ldxdw, dst: 3, src: 2, off: -16}), "variable-offset stack access"},
		{"an unaligned offset", prog(bpfAsm{{op: andk, dst: 2, imm: 7}}, all, bpfInsn{op: ldxdw, dst: 3, src: 2, off: -40}), "misaligned"},
		{"a pointer stored at a variable offset", prog(masked, all, bpfInsn{op: stxdw, dst: 2, src: 1, off: -40}), "variable stack offset"},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			if err := run(tc.obj, 0); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want an error mentioning %q", err, tc.want)
			}
		})
	}
}

// A lookup checked against null reads the value; maps keep their state
// across runs, and the per-CPU value is the running CPU's.
func TestBPFVMMapsAcrossRuns(t *testing.T) {
	t.Parallel()
	const (
		ldxdw = bpfClsLDX | bpfSizeDW | bpfModeMEM
		stdw  = bpfClsST | bpfSizeDW | bpfModeMEM
		mov   = bpfClsALU64 | bpfOpMOV | bpfSrcK
		movx  = bpfClsALU64 | bpfOpMOV | bpfSrcX
		addk  = bpfClsALU64 | bpfOpADD | bpfSrcK
		jne   = bpfClsJMP | bpfJmpJNE | bpfSrcK
	)
	m := &BPFMap{Name: "a", Type: BPFMapPerCPUArray, KeySize: 4, ValueSize: 8, MaxEntries: 2}
	// r0 = ++a[1] on this CPU.
	a := bpfAsm{
		{op: bpfClsLD | bpfSizeDW | bpfModeIMM, dst: 1, src: bpfPseudoMapFD}, {},
		{op: stdw, dst: 10, off: -8, imm: 1},
		{op: movx, dst: 2, src: 10}, {op: addk, dst: 2, imm: -8},
		{op: bpfClsJMP | bpfJmpCALL, imm: 1},
		{op: jne, dst: 0, off: 2},
		{op: mov, dst: 0, imm: 0}, {op: bpfClsJMP | bpfJmpEXIT},
		{op: mov, dst: 1, imm: 1},
		{op: bpfClsSTX | bpfSizeDW | bpfModeATOMIC, dst: 0, src: 1, imm: bpfOpADD},
		{op: ldxdw, dst: 0, src: 0}, {op: bpfClsJMP | bpfJmpEXIT},
	}
	o := bpfTestObject(backend.BPFXdp, "GPL", a, m)
	if err := verifyBPF(o.insns, o.env()); err != nil {
		t.Fatal(err)
	}
	for i, cpu := range []uint32{0, 0, 1, 0} {
		res, err := o.Run(BPFRun{CPU: cpu})
		if err != nil {
			t.Fatal(err)
		}
		if want := []uint64{1, 2, 1, 3}[i]; res.Return != want {
			t.Fatalf("run %d on CPU %d: %d, want %d", i, cpu, res.Return, want)
		}
	}
	if got, _ := m.LookupWord(1); got != 4 {
		t.Fatalf("a[1] summed over the CPUs = %d, want 4", got)
	}
}

// The BTF reader rejects what the kernel's btf_parse rejects.
func TestBPFBTFReaderChecksTypes(t *testing.T) {
	t.Parallel()
	le := binary.LittleEndian
	blob := func(strs string, types ...uint32) []byte {
		var tb []byte
		for _, w := range types {
			tb = le.AppendUint32(tb, w)
		}
		out := le.AppendUint16(nil, btfMagic)
		out = append(out, 1, 0)
		out = le.AppendUint32(out, 24)
		out = le.AppendUint32(out, 0)
		out = le.AppendUint32(out, uint32(len(tb)))
		out = le.AppendUint32(out, uint32(len(tb)))
		out = le.AppendUint32(out, uint32(len(strs)))
		return append(append(out, tb...), strs...)
	}
	strs := "\x00int\x00f\x00a b\x00"
	good := blob(strs,
		1, btfKindInt<<24, 4, 1<<24|32, // [1] int
		0, btfKindFuncProto<<24, 1, // [2] int (void)
		5, btfKindFunc<<24, 2, // [3] f
	)
	b, err := ParseBTF(good)
	if err != nil {
		t.Fatal(err)
	}
	if len(b.Types) != 4 || b.Types[3].Name != "f" || b.Types[3].Kind != btfKindFunc {
		t.Fatalf("types %+v", b.Types)
	}
	for name, bad := range map[string][]byte{
		"a func naming no prototype": blob(strs, 1, btfKindInt<<24, 4, 1<<24|32, 5, btfKindFunc<<24, 1),
		"a func name with a space":   blob(strs, 1, btfKindInt<<24, 4, 1<<24|32, 0, btfKindFuncProto<<24, 1, 7, btfKindFunc<<24, 2),
		"a dangling reference":       blob(strs, 0, btfKindPtr<<24, 9),
		"a string beyond the table":  blob(strs, 99, btfKindInt<<24, 4, 32),
	} {
		if _, err := ParseBTF(bad); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// Mutual tail recursion runs under eBPF, which has no tail jump between
// functions and rejects every cycle of calls: the tail calls become jumps
// within one function (backend bpfTailCalls) at every optimization level,
// and the program computes the recursion's result.
func TestBPFTailCallsRun(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::bpf_tail where
  @[open] import std::bpf

  partial fn even (n : Int) (k : Int) : Int = if n = 0 then k else odd (n -% 1) (k +% 1)
  partial fn odd (n : Int) (k : Int) : Int = if n = 0 then 0 -% k else even (n -% 1) (k +% 2)

  partial fn main (c : XdpMd) : Int ! {Bpf}
    = if even (xdpU8 c 0 & 255) 0 = 0 -% 151 then xdpPass else xdpDrop
`)
	for _, opt := range []int{0, 4} {
		p := Program{Path: "bpf_tail.hi", Src: src, Opt: compiler.Options{Solver: "both", Opt: opt, OptSet: true}}
		obj, err := p.Build("bpfel-unknown-none", nil)
		if err != nil {
			t.Fatalf("opt %d: build: %v", opt, err)
		}
		o, err := LoadBPFObject(obj)
		if err != nil {
			t.Fatalf("opt %d: %v", opt, err)
		}
		// 101 steps: 51 by even (+1) and 50 by odd (+2) reach odd with
		// k = 151, which returns −151: XDP_PASS (2). 100 steps end in even
		// with 150: XDP_DROP (1).
		for frame, want := range map[byte]uint64{101: 2, 100: 1} {
			packet := make([]byte, 64)
			packet[0] = frame
			res, err := o.Run(BPFRun{Packet: packet})
			if err != nil {
				t.Fatalf("opt %d: run %d: %v", opt, frame, err)
			}
			if res.Return != want {
				t.Errorf("opt %d: %d steps: action %d, want %d", opt, frame, res.Return, want)
			}
		}
	}
}

// score stays a call that main passes a 16-word and an 8-word buffer on
// its stack: the calls with the smaller one call score's clone for its
// block size (backend placeBPFModule), and the VM runs main, score and
// the clone to the model's result for every frame.
func TestBPFStackClonesRun(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::bpf_clones where
  @[open] import std::bpf

  total fn load (c : XdpMd) (1 a : Array Int) (off : Nat) (len : Nat) (i : Nat) : Array Int ! {Bpf, alloc}
    decreases len - i
    = if len ≤ i then a else load c (array_set a i (xdpU8 c (off + i) & 255)) off len (i + 1)

  total fn nibbles (a : Array Int) (1 hist : Array Int) (i : Nat) : Array Int ! {alloc}
    decreases 8 - i
    = if 8 ≤ i then hist
      else let k = array_get a i & 15 in nibbles a (array_set hist k (array_get hist k +% 1)) (i + 1)

  total fn rounds (a : Array Int) (hist : Array Int) (i : Nat) (s : Int) : Int
    decreases 8 - i
    = if 8 ≤ i then s
      else let x = array_get a i in
           rounds a hist (i + 1) ((s *% 31 +% x *% array_get a ((x +% s) & 7)) ^ array_get hist (x & 15))

  total fn score (a : Array Int) (s : Int) : Int ! {alloc}
    = rounds a (nibbles a (array_new 16 0) 0) 0 s

  total fn main (c : XdpMd) : Int ! {Bpf, alloc}
    = let a = load c (array_new 16 0) 0 16 0 in
      let b = load c (array_new 8 0) 16 8 0 in
      let s1 = score a 1 in
      let s2 = score b s1 in
      let s3 = score a s2 in
      let s4 = score b s3 in
      if (s4 +% array_get a 15) & 1 = 1 then xdpPass else xdpDrop
`)
	p := Program{Path: "bpf_clones.hi", Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
	obj, err := p.Build("bpfel-unknown-none", nil)
	if err != nil {
		t.Fatal(err)
	}
	o, err := LoadBPFObject(obj)
	if err != nil {
		t.Fatal(err)
	}
	if len(o.Funcs) != 3 {
		t.Fatalf("functions %v, want main, score and its clone", o.Funcs)
	}
	score := func(a []int64, s int64) int64 {
		var hist [16]int64
		for _, x := range a[:8] {
			hist[x&15]++
		}
		for _, x := range a[:8] {
			s = (s*31 + x*a[(x+s)&7]) ^ hist[x&15]
		}
		return s
	}
	actions := map[uint64]bool{}
	for seed := range 16 {
		packet := make([]byte, 64)
		for i := range packet {
			packet[i] = byte(seed*37 + i*i*11 + i)
		}
		var a, b [16]int64
		for i := range 16 {
			a[i] = int64(packet[i])
		}
		for i := range 8 {
			b[i] = int64(packet[16+i])
		}
		s := score(b[:8], score(a[:], score(b[:8], score(a[:], 1))))
		want := uint64(1)
		if (s+a[15])&1 == 1 {
			want = 2
		}
		res, err := o.Run(BPFRun{Packet: packet})
		if err != nil {
			t.Fatalf("frame %d: %v", seed, err)
		}
		if res.Return != want {
			t.Errorf("frame %d: action %d, want %d", seed, res.Return, want)
		}
		actions[want] = true
	}
	if len(actions) != 2 {
		t.Fatalf("actions %v: the frames should both pass and drop", actions)
	}
}
