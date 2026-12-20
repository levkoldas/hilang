package dap

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// popsProgram calls mid with ten arguments, more than the argument
// registers of x86-64 and AArch64: mid pops its stack parameters on
// return (callee-pops), so top resumes after the call with them freed.
const popsProgram = "module example::pops where\n" +
	"  total fn leaf (x : Int) : Int\n" + // 2
	"    = x * x\n" + // 3
	"  total fn mid (a : Int) (b : Int) (c : Int) (d : Int) (e : Int) (f : Int) (g : Int) (h : Int) (i : Int) (j : Int) : Int\n" + // 4
	"    = leaf (a + b + c + d + e + f + g + h + i + j) + 1\n" + // 5
	"  total fn top (n : Int) : Int\n" + // 6
	"    = mid n 1 2 3 4 5 6 7 8 9 + 1\n" + // 7
	"  fn main (n : Int) : Int ! {io}\n" + // 8
	"    = print_string \"go\\n\" + top n\n" // 9

// The backtrace from leaf crosses top's call of mid, a callee that pops
// stack words: top's CFA comes from the rules at its return address,
// where the popped words are already freed, so the unwinder finds top's
// own return address and main above it.
func TestDAPNativeBacktraceThroughCalleePops(t *testing.T) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" && runtime.GOARCH != "arm64" {
		t.Skip("native debugging runs on x86-64 and AArch64 Linux hosts")
	}
	program := filepath.Join(t.TempDir(), "pops.hi")
	if err := os.WriteFile(program, []byte(popsProgram), 0o644); err != nil {
		t.Fatal(err)
	}
	s := startSession(t)
	defer func() {
		if t.Failed() {
			s.transcript(t)
		}
	}()
	s.request("initialize", map[string]any{"adapterID": "hilang"})
	s.event("initialized")
	resp, _ := s.request("launch", map[string]any{"program": program, "args": []string{"6"}, "opt": 0})
	if info := decode[launchInfo](t, resp.Body); info.Mode != "native" || info.PID == 0 {
		t.Fatalf("launch is not native: %+v", info)
	}
	resp, _ = s.request("setBreakpoints", map[string]any{
		"source": map[string]any{"path": program}, "breakpoints": []map[string]any{{"line": 3}},
	})
	bps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	if len(bps) != 1 || !bps[0].Verified || bps[0].Line != 3 {
		t.Fatalf("line breakpoint in leaf: %+v", bps)
	}
	s.request("configurationDone", nil)

	thread := s.stopped("breakpoint").ThreadID
	frames := s.at(thread, "leaf", 3)
	want := []struct {
		name string
		line int
	}{{"leaf", 3}, {"mid", 5}, {"top", 7}, {"main", 9}}
	if len(frames) < len(want) {
		t.Fatalf("backtrace %+v, want %v first", frames, want)
	}
	for i, w := range want {
		if frames[i].Name != w.name || frames[i].Line != w.line {
			t.Fatalf("frame %d is %s at line %d, want %s at line %d: %+v", i, frames[i].Name, frames[i].Line, w.name, w.line, frames)
		}
	}
	if x := s.scopes(frames[0].ID)["Locals"]["x"]; x != "51" {
		t.Fatalf("leaf's x = %q, want 51", x)
	}

	s.request("setBreakpoints", map[string]any{"source": map[string]any{"path": program}, "breakpoints": []any{}})
	s.request("continue", map[string]any{"threadId": thread})
	s.event("exited")
	s.event("terminated")
	s.close()
}
