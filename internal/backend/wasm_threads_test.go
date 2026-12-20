package backend

import (
	"bytes"
	"strings"
	"testing"

	"hilang/internal/hash"
)

// wasi_thread_start is the child half of the spawn axiom: machine
// validation accepts a wasi-threads module only with its canonical code,
// so a thread entry that takes another arena chunk is an error.
func TestWasmThreadStartIsCanonical(t *testing.T) {
	m, rep, err := Lower(loadTestdata(t, "threads.hi"), hash.Hash{}, Options{Target: WASM32, CPU: featureSet(FeatureThreads), Opt: 2}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	if _, err := Allocate(m, 2); err != nil {
		t.Fatal(err)
	}
	obj, err := EncodeObject(m)
	if err != nil {
		t.Fatal(err)
	}
	code := obj.Text
	if err := validateWasmModule(m, code, &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.MachineDecoded) > 0 {
		t.Fatalf("not machine-proved: %v", rep.MachineDecoded)
	}
	info, err := parseWasmModule(code)
	if err != nil {
		t.Fatal(err)
	}
	if !info.sharedMemory || !info.hasThreadStart {
		t.Fatalf("shared memory %t, thread start %t", info.sharedMemory, info.hasThreadStart)
	}
	span := info.bodies[info.threadStart-uint32(len(info.imports))]
	body := code[span[0]:span[1]]
	// One i64 local, then i32.const threadChunkPages; memory.grow.
	chunk := append(appendWasmSLEB([]byte{0x01, 0x01, 0x7e, 0x41}, threadChunkPages), 0x40, 0x00)
	if !bytes.HasPrefix(body, chunk) {
		t.Fatalf("thread entry starts % x", body[:min(len(body), len(chunk))])
	}
	bad := bytes.Clone(code)
	bad[span[0]+4] ^= 1 // one page more
	err = validateWasmModule(m, bad, &Report{})
	if err == nil || !strings.Contains(err.Error(), "differs from its canonical code") {
		t.Fatalf("a changed thread entry: %v", err)
	}
}
