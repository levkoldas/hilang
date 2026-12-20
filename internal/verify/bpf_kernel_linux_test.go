//go:build linux

package verify

import (
	"encoding/binary"
	"errors"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"golang.org/x/sys/unix"

	"hilang/internal/backend"
)

// The kernel's verifier is the authority on eBPF programs. As root, the
// fixtures are loaded through bpf(2) exactly as the model loaded them
// (BTF, maps, relocated instructions, func_info and line_info), and the
// XDP program is run by BPF_PROG_TEST_RUN against the model's results.
// Without root (CAP_BPF and CAP_PERFMON or CAP_SYS_ADMIN) or bpf(2) the
// test is skipped, saying why.

// bpfSys is one bpf(2) call on the attribute bytes attr.
func bpfSys(cmd int, attr []byte) (int, error) {
	r, _, errno := unix.Syscall(unix.SYS_BPF, uintptr(cmd), uintptr(unsafe.Pointer(&attr[0])), uintptr(len(attr)))
	runtime.KeepAlive(attr)
	if errno != 0 {
		return -1, errno
	}
	return int(r), nil
}

func bpfPtr(b []byte) uint64 {
	if len(b) == 0 {
		return 0
	}
	return uint64(uintptr(unsafe.Pointer(&b[0])))
}

// bpfKernelProgram is a program loaded into the kernel.
type bpfKernelProgram struct {
	fd   int
	maps []int
	fds  []int
}

func (p *bpfKernelProgram) close() {
	for _, fd := range p.fds {
		unix.Close(fd)
	}
}

// bpfKernelLoad loads o through bpf(2): its BTF, its maps, and the
// program with the map loads patched to the maps' descriptors.
func bpfKernelLoad(t *testing.T, o *BPFObject) *bpfKernelProgram {
	t.Helper()
	le := binary.LittleEndian
	p := &bpfKernelProgram{}
	log := make([]byte, 1<<20)
	// BPF_BTF_LOAD: btf, btf_log_buf, btf_size, btf_log_size, btf_log_level.
	attr := make([]byte, 128)
	le.PutUint64(attr[0:], bpfPtr(o.btf))
	le.PutUint64(attr[8:], bpfPtr(log))
	le.PutUint32(attr[16:], uint32(len(o.btf)))
	le.PutUint32(attr[20:], uint32(len(log)))
	le.PutUint32(attr[24:], 1)
	btf, err := bpfSys(unix.BPF_BTF_LOAD, attr)
	runtime.KeepAlive(o.btf)
	if err != nil {
		t.Fatalf("BPF_BTF_LOAD: %v\n%s", err, cString(log))
	}
	p.fds = append(p.fds, btf)
	for _, m := range o.Maps {
		// BPF_MAP_CREATE: map_type, key_size, value_size, max_entries,
		// map_flags, inner_map_fd, numa_node, map_name[16].
		attr := make([]byte, 128)
		le.PutUint32(attr[0:], m.Type)
		le.PutUint32(attr[4:], m.KeySize)
		le.PutUint32(attr[8:], m.ValueSize)
		le.PutUint32(attr[12:], m.MaxEntries)
		copy(attr[28:43], m.Name)
		fd, err := bpfSys(unix.BPF_MAP_CREATE, attr)
		if err != nil {
			p.close()
			t.Fatalf("BPF_MAP_CREATE %s: %v", m.Name, err)
		}
		p.maps = append(p.maps, fd)
		p.fds = append(p.fds, fd)
	}
	code := make([]byte, 8*len(o.insns))
	for i, in := range o.insns {
		imm := in.imm
		if in.op == bpfClsLD|bpfSizeDW|bpfModeIMM && in.src == bpfPseudoMapFD {
			imm = int32(p.maps[in.imm])
		}
		code[8*i] = in.op
		code[8*i+1] = in.src<<4 | in.dst
		le.PutUint16(code[8*i+2:], uint16(in.off))
		le.PutUint32(code[8*i+4:], uint32(imm))
	}
	var funcInfo, lineInfo []byte
	for i, s := range bpfSubprogStarts(o.insns) {
		funcInfo = le.AppendUint32(le.AppendUint32(funcInfo, uint32(s)), o.funcTypes[i])
	}
	for _, l := range o.Lines {
		lineInfo = le.AppendUint32(lineInfo, uint32(l.Insn))
		for _, w := range l.raw {
			lineInfo = le.AppendUint32(lineInfo, w)
		}
	}
	types := map[backend.BPFContext]uint32{
		backend.BPFSocket: 1, backend.BPFKprobe: 2, backend.BPFTracepoint: 5, backend.BPFXdp: 6,
	}
	license := append([]byte(o.License), 0)
	attr = make([]byte, 144)
	le.PutUint32(attr[0:], types[o.Context])
	le.PutUint32(attr[4:], uint32(len(o.insns)))
	le.PutUint64(attr[8:], bpfPtr(code))
	le.PutUint64(attr[16:], bpfPtr(license))
	le.PutUint32(attr[24:], 1) // log_level
	le.PutUint32(attr[28:], uint32(len(log)))
	le.PutUint64(attr[32:], bpfPtr(log))
	copy(attr[48:63], o.Funcs[0].Name)
	le.PutUint32(attr[72:], uint32(btf))
	le.PutUint32(attr[76:], 8)
	le.PutUint64(attr[80:], bpfPtr(funcInfo))
	le.PutUint32(attr[88:], uint32(len(funcInfo)/8))
	if len(lineInfo) > 0 {
		le.PutUint32(attr[92:], 16)
		le.PutUint64(attr[96:], bpfPtr(lineInfo))
		le.PutUint32(attr[104:], uint32(len(lineInfo)/16))
	}
	fd, err := bpfSys(unix.BPF_PROG_LOAD, attr)
	runtime.KeepAlive(code)
	runtime.KeepAlive(license)
	runtime.KeepAlive(funcInfo)
	runtime.KeepAlive(lineInfo)
	if err != nil {
		p.close()
		t.Fatalf("BPF_PROG_LOAD: %v; the verifier says:\n%s", err, cString(log))
	}
	p.fd = fd
	p.fds = append(p.fds, fd)
	return p
}

func cString(b []byte) string {
	if i := strings.IndexByte(string(b), 0); i >= 0 {
		b = b[:i]
	}
	return string(b)
}

// bpfKernelLookup reads the 8-byte value at key of a shared map.
func bpfKernelLookup(fd int, key []byte) (uint64, error) {
	value := make([]byte, 8)
	attr := make([]byte, 32)
	binary.LittleEndian.PutUint32(attr[0:], uint32(fd))
	binary.LittleEndian.PutUint64(attr[8:], bpfPtr(key))
	binary.LittleEndian.PutUint64(attr[16:], bpfPtr(value))
	_, err := bpfSys(unix.BPF_MAP_LOOKUP_ELEM, attr)
	runtime.KeepAlive(key)
	runtime.KeepAlive(value)
	return binary.LittleEndian.Uint64(value), err
}

// bpfKernelRun runs an XDP program on frame (BPF_PROG_TEST_RUN) and
// returns its action.
func bpfKernelRun(t *testing.T, fd int, frame []byte) uint32 {
	t.Helper()
	out := make([]byte, len(frame)+256)
	attr := make([]byte, 80)
	le := binary.LittleEndian
	le.PutUint32(attr[0:], uint32(fd))
	le.PutUint32(attr[8:], uint32(len(frame)))
	le.PutUint32(attr[12:], uint32(len(out)))
	le.PutUint64(attr[16:], bpfPtr(frame))
	le.PutUint64(attr[24:], bpfPtr(out))
	le.PutUint32(attr[32:], 1)
	if _, err := bpfSys(unix.BPF_PROG_TEST_RUN, attr); err != nil {
		t.Fatalf("BPF_PROG_TEST_RUN: %v", err)
	}
	runtime.KeepAlive(frame)
	runtime.KeepAlive(out)
	return le.Uint32(attr[4:])
}

func TestBPFKernelLoadsFixtures(t *testing.T) {
	if os.Geteuid() != 0 {
		t.Skip("skipped: loading programs through bpf(2) needs root (CAP_BPF with CAP_PERFMON, or CAP_SYS_ADMIN)")
	}
	if _, err := bpfSys(unix.BPF_PROG_LOAD, make([]byte, 144)); errors.Is(err, unix.ENOSYS) || errors.Is(err, unix.EPERM) {
		t.Skipf("skipped: bpf(2) is not available: %v", err)
	}
	t.Run("xdp_counter", func(t *testing.T) {
		o, err := LoadBPFObject(bpfBuildFixture(t, "xdp_counter.hi"))
		if err != nil {
			t.Fatal(err)
		}
		model, err := LoadBPFObject(bpfBuildFixture(t, "xdp_counter.hi"))
		if err != nil {
			t.Fatal(err)
		}
		p := bpfKernelLoad(t, o)
		defer p.close()
		frames := [][]byte{bpfEthernet(0x0800, 6, 0x0a000001), bpfEthernet(0x0800, 17, 0x0a000002), bpfEthernet(0x0806, 0, 0), bpfEthernet(0x0800, 6, 0x0a000001)}
		for i, f := range frames {
			res, err := model.Run(BPFRun{Packet: f})
			if err != nil {
				t.Fatal(err)
			}
			if got := bpfKernelRun(t, p.fd, f); uint64(got) != res.Return {
				t.Fatalf("frame %d: the kernel's action %d, the model's %d", i, got, res.Return)
			}
		}
		sources := model.Map("sources")
		fd := p.maps[slices.IndexFunc(o.Maps, func(m *BPFMap) bool { return m.Name == "sources" })]
		for _, key := range []uint64{0x0a000001, 0x0a000002} {
			got, err := bpfKernelLookup(fd, sources.Key(key))
			want, _ := sources.LookupWord(key)
			if err != nil || got != want {
				t.Fatalf("sources[%#x]: kernel %d (%v), model %d", key, got, err, want)
			}
		}
	})
	t.Run("kprobe_counter", func(t *testing.T) {
		o, err := LoadBPFObject(bpfBuildFixture(t, "kprobe_counter.hi"))
		if err != nil {
			t.Fatal(err)
		}
		bpfKernelLoad(t, o).close() // the verifier accepts it
	})
}
