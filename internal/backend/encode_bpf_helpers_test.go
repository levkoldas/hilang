package backend

import (
	"strings"
	"testing"
)

// bpfTestProgram is an XDP program with one hash map m.
func bpfTestProgram(insts []Inst, term Term) *Module {
	return &Module{
		Entry: "main", Target: BPF,
		BPF: &BPFProgram{Section: "xdp", Context: BPFXdp, License: BPFDefaultLicense,
			Maps: []BPFMap{{Name: "m", Symbol: "m", Kind: BPFMapHash, Key: "Int", Value: "Int", KeySize: 8, ValueSize: 8, MaxEntries: 4}}},
		Functions: []Function{{Name: "main", Blocks: []Block{{Label: "entry", Insts: insts, Term: term}}}},
	}
}

// A map lookup stages its key and default in the scratch words below the
// spill slots before the call (the helper reads initialized stack), loads
// the map with a relocated lddw, and dereferences the result only on the
// branch where it is not null; the default comes back from the stack,
// since the call clobbers r1–r5.
func TestBPFHelperLookupChecksNullBeforeDereference(t *testing.T) {
	code, _, relocs, _, _, err := encodeBPFModule(bpfTestProgram([]Inst{
		{Op: OpCall, Dst: bpfTestReg(1), Target: bpfRuntimeMap + "m"},
		{Op: OpCall, Dst: bpfTestReg(0), Target: bpfRuntimeLookup, Args: []Value{bpfTestReg(1), bpfTestImm(5), bpfTestImm(9)}},
	}, Term{Kind: TermExit, Value: bpfTestReg(0)}))
	if err != nil {
		t.Fatal(err)
	}
	bpfTestExpect(t, code,
		[]byte{0x18, 0x14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, // r4 = map m ll (src_reg 1)
		[]byte{0xbf, 0x47, 0, 0, 0, 0, 0, 0},                         // r7 = r4
		[]byte{0xb7, 0x05, 0, 0, 0x09, 0, 0, 0},                      // r5 = 9
		[]byte{0x7b, 0x5a, 0xf0, 0xff, 0, 0, 0, 0},                   // *(u64 *)(r10 - 16) = r5
		[]byte{0xb7, 0x05, 0, 0, 0x05, 0, 0, 0},                      // r5 = 5
		[]byte{0x7b, 0x5a, 0xf8, 0xff, 0, 0, 0, 0},                   // *(u64 *)(r10 - 8) = r5
		[]byte{0xbf, 0x71, 0, 0, 0, 0, 0, 0},                         // r1 = r7
		[]byte{0xbf, 0xa2, 0, 0, 0, 0, 0, 0},                         // r2 = r10
		[]byte{0x07, 0x02, 0, 0, 0xf8, 0xff, 0xff, 0xff},             // r2 += -8
		[]byte{0x85, 0x00, 0, 0, 0x01, 0, 0, 0},                      // call bpf_map_lookup_elem
		[]byte{0x15, 0x00, 0x02, 0x00, 0, 0, 0, 0},                   // if r0 == 0 goto +2
		[]byte{0x79, 0x00, 0, 0, 0, 0, 0, 0},                         // r0 = *(u64 *)(r0 + 0)
		[]byte{0x05, 0x00, 0x01, 0x00, 0, 0, 0, 0},                   // goto +1
		[]byte{0x79, 0xa0, 0xf0, 0xff, 0, 0, 0, 0},                   // r0 = *(u64 *)(r10 - 16)
		bpfTestExitInsn,
	)
	if len(relocs) != 1 || relocs[0] != (Reloc{Offset: 0, Kind: RelocBPF64, Symbol: "m"}) {
		t.Fatalf("relocations %+v, want the lddw of m", relocs)
	}
}

// An XDP packet read bounds a register offset to 0..65535 first, then
// compares data + offset + size with data_end and reads through the
// compared pointer with a negative offset: the verifier sees the access
// inside the range the comparison proved. Big-endian 16-bit, −1 past the
// end.
func TestBPFHelperXDPPacketReadIsBoundedByDataEnd(t *testing.T) {
	code, _, _, _, _, err := encodeBPFModule(bpfTestProgram([]Inst{
		{Op: OpCall, Dst: bpfTestReg(0), Target: bpfRuntimePacket + "2", Args: []Value{bpfTestReg(1), bpfTestReg(3)}},
	}, Term{Kind: TermExit, Value: bpfTestReg(0)}))
	if err != nil {
		t.Fatal(err)
	}
	bpfTestExpect(t, code,
		[]byte{0x25, 0x02, 0x0a, 0x00, 0xff, 0xff, 0, 0}, // if r2 > 0xffff goto +10
		[]byte{0xbf, 0x74, 0, 0, 0, 0, 0, 0},             // r4 = r7 (ctx)
		[]byte{0x61, 0x44, 0, 0, 0, 0, 0, 0},             // r4 = *(u32 *)(r4 + 0) (data)
		[]byte{0x0f, 0x24, 0, 0, 0, 0, 0, 0},             // r4 += r2
		[]byte{0x07, 0x04, 0, 0, 0x02, 0, 0, 0},          // r4 += 2
		[]byte{0xbf, 0x75, 0, 0, 0, 0, 0, 0},             // r5 = r7
		[]byte{0x61, 0x55, 0x04, 0, 0, 0, 0, 0},          // r5 = *(u32 *)(r5 + 4) (data_end)
		[]byte{0x2d, 0x54, 0x03, 0x00, 0, 0, 0, 0},       // if r4 > r5 goto +3
		[]byte{0x69, 0x44, 0xfe, 0xff, 0, 0, 0, 0},       // r4 = *(u16 *)(r4 - 2)
		[]byte{0xdc, 0x04, 0, 0, 0x10, 0, 0, 0},          // r4 = be16 r4
		[]byte{0x05, 0x00, 0x01, 0x00, 0, 0, 0, 0},       // goto +1
		[]byte{0xb7, 0x04, 0, 0, 0xff, 0xff, 0xff, 0xff}, // r4 = -1
		[]byte{0xbf, 0x40, 0, 0, 0, 0, 0, 0},             // r0 = r4
		bpfTestExitInsn,
	)
}

// A context load is checked against the program type's context: xdp_md
// has 4-byte fields at 12, 16 and 20, and no field at 2.
func TestBPFHelperContextLoadIsTyped(t *testing.T) {
	load := func(target string) error {
		_, _, _, _, _, err := encodeBPFModule(bpfTestProgram([]Inst{
			{Op: OpCall, Dst: bpfTestReg(0), Target: target, Args: []Value{bpfTestReg(1)}},
		}, Term{Kind: TermExit, Value: bpfTestReg(0)}))
		return err
	}
	if err := load(bpfRuntimeCtxLoad + "12$4"); err != nil {
		t.Fatalf("ingress_ifindex: %v", err)
	}
	if err := load(bpfRuntimeCtxLoad + "2$2"); err == nil || !strings.Contains(err.Error(), "no 2-byte field at 2") {
		t.Fatalf("a read inside data: %v", err)
	}
}

// The scratch words count toward the frame the call-graph check sums.
func TestBPFHelperScratchIsPartOfTheFrame(t *testing.T) {
	fn := Function{Name: "f", Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpMov, Dst: bpfTestSlot(16), A: bpfTestImm(1)},
		{Op: OpCall, Dst: bpfTestReg(0), Target: bpfRuntimeAdd, Args: []Value{bpfTestReg(1), bpfTestImm(1), bpfTestImm(1)}},
	}, Term: Term{Kind: TermReturn, Value: bpfTestReg(0)}}}}
	if got := bpfSpillBytes(fn); got != 24+3*8 {
		t.Fatalf("frame of %d bytes, want 24 of spill slots and 24 of scratch", got)
	}
}

// trace_printk formats are checked at compile time: word conversions
// only, at most three.
func TestBPFPrintkFormatChecks(t *testing.T) {
	for format, ok := range map[string]bool{
		"x=%lld y=%u %%\n":                true,
		"%s":                              false,
		"%d %d %d %d":                     false,
		strings.Repeat("a", bpfMaxFormat): false,
	} {
		if err := checkPrintkFormat(format); (err == nil) != ok {
			t.Errorf("%q: %v", format, err)
		}
	}
}
