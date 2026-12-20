package dap

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func framed(body string) string {
	return fmt.Sprintf("Content-Length: %d\r\n\r\n%s", len(body), body)
}

func TestDAPAdapterInitializeDisconnect(t *testing.T) {
	in := strings.Join([]string{
		framed(`{"seq":1,"type":"request","command":"initialize","arguments":{}}`),
		framed(`{"seq":2,"type":"request","command":"disconnect","arguments":{}}`),
	}, "")
	adapter, err := New(Options{Stdio: true})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := adapter.Serve(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"command":"initialize"`) {
		t.Fatalf("no initialize response: %s", out.String())
	}
}

// client drives an adapter over pipes the way an editor does.
// Messages are read on their own goroutine, as an editor does, so the
// adapter never blocks writing events while a request is being sent.
type client struct {
	t      *testing.T
	in     io.WriteCloser
	msgs   chan []byte
	errs   chan error
	seq    int
	served chan error
	log    []string // every message, for the transcript
}

type wire struct {
	Type       string          `json:"type"`
	Command    string          `json:"command"`
	Event      string          `json:"event"`
	RequestSeq int             `json:"request_seq"`
	Success    bool            `json:"success"`
	Message    string          `json:"message"`
	Body       json.RawMessage `json:"body"`
}

// stall receives shortly before the deadline of the test binary (go test
// -timeout), when a test stops waiting for a message: a session that stops
// answering fails its test, with what it received, rather than the binary
// panicking. The wait has no shorter bound, since the first launch in a
// test binary elaborates the standard library, which takes long on a
// loaded machine. Without a deadline the channel is nil: the wait is
// unbounded, as the run asked. stop releases the timer.
func stall(t *testing.T) (c <-chan time.Time, stop func() bool) {
	deadline, ok := t.Deadline()
	if !ok {
		return nil, func() bool { return false }
	}
	timer := time.NewTimer(time.Until(deadline) - min(10*time.Second, time.Until(deadline)/10))
	return timer.C, timer.Stop
}

func startSession(t *testing.T) *client {
	adapter, err := New(Options{Stdio: true})
	if err != nil {
		t.Fatal(err)
	}
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	// A failed test ends the session: the adapter ends the program at
	// the end of its input.
	t.Cleanup(func() { inW.Close() })
	s := &client{t: t, in: inW, msgs: make(chan []byte, 1024), errs: make(chan error, 1), served: make(chan error, 1)}
	go func() {
		s.served <- adapter.Serve(inR, outW)
		outW.Close()
	}()
	go func() {
		r := bufio.NewReader(outR)
		for {
			m, err := readRaw(r)
			if err != nil {
				s.errs <- err
				return
			}
			s.msgs <- m
		}
	}()
	return s
}

func (s *client) read() wire {
	s.t.Helper()
	var m []byte
	expired, stop := stall(s.t)
	defer stop()
	start := time.Now()
	select {
	case m = <-s.msgs:
	case <-expired:
		s.t.Fatalf("the adapter sent nothing for %v, until the test deadline", time.Since(start))
	case err := <-s.errs:
		// Messages read before the error come first.
		select {
		case m = <-s.msgs:
			s.errs <- err
		default:
			s.t.Fatal(err)
		}
	}
	s.log = append(s.log, "<- "+string(m))
	var w wire
	if err := json.Unmarshal(m, &w); err != nil {
		s.t.Fatal(err)
	}
	return w
}

func readRaw(r *bufio.Reader) ([]byte, error) {
	var n int
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return nil, err
		}
		line = strings.TrimRight(line, "\r\n")
		if line == "" {
			break
		}
		if _, err := fmt.Sscanf(line, "Content-Length: %d", &n); err != nil {
			return nil, err
		}
	}
	b := make([]byte, n)
	_, err := io.ReadFull(r, b)
	return b, err
}

// request sends a request and returns its response, collecting the events
// the adapter sends before it.
func (s *client) request(command string, args any) (wire, []wire) {
	s.t.Helper()
	s.seq++
	b, err := json.Marshal(map[string]any{"seq": s.seq, "type": "request", "command": command, "arguments": args})
	if err != nil {
		s.t.Fatal(err)
	}
	s.log = append(s.log, "-> "+string(b))
	if _, err := io.WriteString(s.in, framed(string(b))); err != nil {
		s.t.Fatal(err)
	}
	var events []wire
	for {
		w := s.read()
		if w.Type == "response" && w.RequestSeq == s.seq {
			if !w.Success {
				s.t.Fatalf("%s failed: %s", command, w.Message)
			}
			return w, events
		}
		events = append(events, w)
	}
}

// event reads messages until the named event arrives, returning it and
// the events before it.
func (s *client) event(name string) (wire, []wire) {
	s.t.Helper()
	var before []wire
	for {
		w := s.read()
		if w.Type == "event" && w.Event == name {
			return w, before
		}
		before = append(before, w)
	}
}

func (s *client) close() {
	s.t.Helper()
	s.request("disconnect", nil)
	s.in.Close()
	if err := <-s.served; err != nil {
		s.t.Fatal(err)
	}
}

func decode[T any](t *testing.T, raw json.RawMessage) T {
	t.Helper()
	var v T
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("%v: %s", err, raw)
	}
	return v
}

type stoppedBody struct {
	Reason           string `json:"reason"`
	ThreadID         int    `json:"threadId"`
	Description      string `json:"description"`
	HitBreakpointIDs []int  `json:"hitBreakpointIds"`
}

// stopped waits for the next stop and checks its reason.
func (s *client) stopped(reason string) stoppedBody {
	s.t.Helper()
	w, _ := s.event("stopped")
	st := decode[stoppedBody](s.t, w.Body)
	if st.Reason != reason {
		s.t.Fatalf("stopped for %q (%s), want %q", st.Reason, st.Description, reason)
	}
	return st
}

func (s *client) stack(thread int) []stackFrame {
	s.t.Helper()
	resp, _ := s.request("stackTrace", map[string]any{"threadId": thread})
	return decode[struct {
		StackFrames []stackFrame `json:"stackFrames"`
	}](s.t, resp.Body).StackFrames
}

// scopes are a frame's scopes by name, each with its variables.
func (s *client) scopes(frameID int) map[string]map[string]string {
	s.t.Helper()
	resp, _ := s.request("scopes", map[string]any{"frameId": frameID})
	out := map[string]map[string]string{}
	for _, sc := range decode[struct {
		Scopes []scope `json:"scopes"`
	}](s.t, resp.Body).Scopes {
		resp, _ := s.request("variables", map[string]any{"variablesReference": sc.VariablesReference})
		vars := map[string]string{}
		for _, v := range decode[struct {
			Variables []variable `json:"variables"`
		}](s.t, resp.Body).Variables {
			vars[v.Name] = v.Value
		}
		out[sc.Name] = vars
	}
	return out
}

// at checks that the innermost frame is fn at line, and returns the stack.
func (s *client) at(thread int, fn string, line int) []stackFrame {
	s.t.Helper()
	frames := s.stack(thread)
	if len(frames) == 0 || frames[0].Name != fn || frames[0].Line != line {
		s.t.Fatalf("stopped in %+v, want %s at line %d", frames, fn, line)
	}
	return frames
}

// output is everything the adapter sent as output of a category.
func (s *client) output(category string) string {
	var b strings.Builder
	for _, line := range s.log {
		raw, ok := strings.CutPrefix(line, "<- ")
		if !ok {
			continue
		}
		var e struct {
			Event string `json:"event"`
			Body  struct {
				Category string `json:"category"`
				Output   string `json:"output"`
			} `json:"body"`
		}
		if json.Unmarshal([]byte(raw), &e) == nil && e.Event == "output" && e.Body.Category == category {
			b.WriteString(e.Body.Output)
		}
	}
	return b.String()
}

func (s *client) transcript(t *testing.T) {
	t.Helper()
	for _, line := range s.log {
		t.Log(line)
	}
}

// callsProgram calls sq from add twice: add 6 1 and add 2 6.
const callsProgram = "module example::calls where\n" +
	"  total fn sq (x : Int) : Int\n" + // 2
	"    = x * x\n" + // 3
	"  total fn add (a : Int) (b : Int) : Int\n" + // 4
	"    = sq a + b\n" + // 5
	"  fn main (n : Int) : Int ! {io}\n" + // 6
	"    = print_string \"go\\n\" + add n 1 + add (n - 4) n\n" // 7

// TestDAPNativeSessionDebugsTheCompiledProgram debugs calls that stay
// calls: at opt 0 add and sq keep their own code, so the session steps
// through call instructions, unwinds physical frames and recovers
// callee-saved registers. TestDAPNativeSessionDebugsInlinedCalls debugs
// the same program at hic's default level, where every call is inlined.
func TestDAPNativeSessionDebugsTheCompiledProgram(t *testing.T) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" && runtime.GOARCH != "arm64" {
		t.Skip("native debugging runs on x86-64 and AArch64 Linux hosts")
	}
	dir := t.TempDir()
	program := filepath.Join(dir, "calls.hi")
	if err := os.WriteFile(program, []byte(callsProgram), 0o644); err != nil {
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
	info := decode[launchInfo](t, resp.Body)
	if info.Mode != "native" || info.PID == 0 {
		t.Fatalf("launch is not native: %+v", info)
	}
	resp, _ = s.request("setFunctionBreakpoints", map[string]any{"breakpoints": []map[string]any{{"name": "add"}}})
	fbps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	if len(fbps) != 1 || !fbps[0].Verified || fbps[0].Line != 4 {
		t.Fatalf("function breakpoint on add: %+v", fbps)
	}
	s.request("configurationDone", nil)

	// The entry of add, called as add 6 1 from main.
	st := s.stopped("function breakpoint")
	if len(st.HitBreakpointIDs) != 1 || st.HitBreakpointIDs[0] != fbps[0].ID {
		t.Fatalf("hit breakpoints %v, want [%d]", st.HitBreakpointIDs, fbps[0].ID)
	}
	thread := st.ThreadID
	frames := s.at(thread, "add", 4)
	if len(frames) < 3 || frames[1].Name != "main" || frames[1].Line != 7 {
		t.Fatalf("add is not called from main at line 7: %+v", frames)
	}
	scopes := s.scopes(frames[0].ID)
	if got := scopes["Locals"]; got["a"] != "6" || got["b"] != "1" {
		t.Fatalf("add's parameters: %v, want a = 6, b = 1", got)
	}
	if row := scopes["EffectRow"]["row"]; row != "∅" {
		t.Fatalf("add's effect row %q", row)
	}
	// main's n is in rbx, which add has not changed yet: the unwinder
	// recovers it for the caller's frame.
	if n := s.scopes(frames[1].ID)["Locals"]["n"]; n != "6" {
		t.Fatalf("main's n = %q, want 6", n)
	}
	if main := s.scopes(frames[1].ID)["EffectRow"]["row"]; main != "{io}" {
		t.Fatalf("main's effect row %q", main)
	}
	resp, _ = s.request("evaluate", map[string]any{"expression": "a", "frameId": frames[0].ID})
	if !strings.Contains(string(resp.Body), `"result":"6"`) {
		t.Fatalf("evaluate a: %s", resp.Body)
	}

	s.request("next", map[string]any{"threadId": thread})
	s.stopped("step")
	s.at(thread, "add", 5)

	s.request("stepIn", map[string]any{"threadId": thread})
	s.stopped("step")
	frames = s.at(thread, "sq", 3)
	if frames[1].Name != "add" || frames[1].Line != 5 {
		t.Fatalf("sq is not called from add at line 5: %+v", frames)
	}
	if x := s.scopes(frames[0].ID)["Locals"]["x"]; x != "6" {
		t.Fatalf("sq's x = %q, want 6", x)
	}

	s.request("stepOut", map[string]any{"threadId": thread})
	s.stopped("step")
	s.at(thread, "add", 5)

	// Past the end of add: back in main.
	s.request("next", map[string]any{"threadId": thread})
	s.stopped("step")
	s.at(thread, "main", 7)

	s.request("setFunctionBreakpoints", map[string]any{"breakpoints": []any{}})
	resp, _ = s.request("setBreakpoints", map[string]any{
		"source": map[string]any{"path": program}, "breakpoints": []map[string]any{{"line": 5}},
	})
	lbps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	if len(lbps) != 1 || !lbps[0].Verified || lbps[0].Line != 5 {
		t.Fatalf("line breakpoint in add's body: %+v", lbps)
	}

	// The second call, add 2 6, stops at its body.
	s.request("continue", map[string]any{"threadId": thread})
	st = s.stopped("breakpoint")
	if len(st.HitBreakpointIDs) != 1 || st.HitBreakpointIDs[0] != lbps[0].ID {
		t.Fatalf("hit breakpoints %v, want [%d]", st.HitBreakpointIDs, lbps[0].ID)
	}
	frames = s.at(thread, "add", 5)
	if b := s.scopes(frames[0].ID)["Locals"]["b"]; b != "6" {
		t.Fatalf("second add's b = %q, want 6", b)
	}

	// next runs the call of sq to its return and stops back in main.
	s.request("next", map[string]any{"threadId": thread})
	s.stopped("step")
	s.at(thread, "main", 7)

	_, before := s.request("continue", map[string]any{"threadId": thread})
	exited, more := s.event("exited")
	for _, e := range append(before, more...) {
		if e.Event == "stopped" {
			t.Fatalf("stopped again: %s", e.Body)
		}
	}
	if out := s.output("stdout"); out != "go\n" {
		t.Fatalf("program output %q, want \"go\\n\"", out)
	}
	if code := decode[struct {
		ExitCode int `json:"exitCode"`
	}](t, exited.Body).ExitCode; code != 3+37+10 {
		t.Fatalf("exit code %d, want 50", code)
	}
	s.event("terminated")
	s.close()
	if testing.Verbose() {
		s.transcript(t)
	}
}

func TestDAPNativeSessionDebugsInlinedCalls(t *testing.T) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" && runtime.GOARCH != "arm64" {
		t.Skip("native debugging runs on x86-64 and AArch64 Linux hosts")
	}
	dir := t.TempDir()
	program := filepath.Join(dir, "calls.hi")
	if err := os.WriteFile(program, []byte(callsProgram), 0o644); err != nil {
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
	resp, _ := s.request("launch", map[string]any{"program": program, "args": []string{"6"}})
	if info := decode[launchInfo](t, resp.Body); info.Mode != "native" || info.PID == 0 {
		t.Fatalf("launch is not native: %+v", info)
	}
	// add has no code of its own: the breakpoint binds to both of its
	// inlined calls.
	resp, _ = s.request("setFunctionBreakpoints", map[string]any{"breakpoints": []map[string]any{{"name": "add"}}})
	fbps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	if len(fbps) != 1 || !fbps[0].Verified || fbps[0].Line != 4 {
		t.Fatalf("function breakpoint on add: %+v", fbps)
	}
	s.request("configurationDone", nil)

	// add 6 1 starts with the inlined sq 6, which the stop has not
	// entered yet: add is at its call of sq, main at its call of add.
	st := s.stopped("function breakpoint")
	thread := st.ThreadID
	frames := s.at(thread, "add", 5)
	if len(frames) < 3 || frames[1].Name != "main" || frames[1].Line != 7 {
		t.Fatalf("add is not called from main at line 7: %+v", frames)
	}
	scopes := s.scopes(frames[0].ID)
	if got := scopes["Locals"]; got["a"] != "6" || got["b"] != "1" {
		t.Fatalf("add's parameters: %v, want a = 6, b = 1", got)
	}
	if row := scopes["EffectRow"]["row"]; row != "∅" {
		t.Fatalf("add's effect row %q", row)
	}
	if main := s.scopes(frames[1].ID); main["Locals"]["n"] != "6" || main["EffectRow"]["row"] != "{io}" {
		t.Fatalf("main's scopes: %v", main)
	}

	// stepIn enters the inlined sq without running.
	s.request("stepIn", map[string]any{"threadId": thread})
	s.stopped("step")
	frames = s.at(thread, "sq", 3)
	if frames[1].Name != "add" || frames[1].Line != 5 {
		t.Fatalf("sq is not called from add at line 5: %+v", frames)
	}
	if x := s.scopes(frames[0].ID)["Locals"]["x"]; x != "6" {
		t.Fatalf("sq's x = %q, want 6", x)
	}
	resp, _ = s.request("evaluate", map[string]any{"expression": "x", "frameId": frames[0].ID})
	if !strings.Contains(string(resp.Body), `"result":"6"`) {
		t.Fatalf("evaluate x: %s", resp.Body)
	}
	// stepOut runs sq's code and stops in add after it.
	s.request("stepOut", map[string]any{"threadId": thread})
	s.stopped("step")
	s.at(thread, "add", 5)

	// A line breakpoint in sq binds to both of its inlined copies; the
	// one not run yet is the one in add 2 6.
	s.request("setFunctionBreakpoints", map[string]any{"breakpoints": []any{}})
	resp, _ = s.request("setBreakpoints", map[string]any{
		"source": map[string]any{"path": program}, "breakpoints": []map[string]any{{"line": 3}},
	})
	lbps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	if len(lbps) != 1 || !lbps[0].Verified || lbps[0].Line != 3 {
		t.Fatalf("line breakpoint in sq: %+v", lbps)
	}
	s.request("continue", map[string]any{"threadId": thread})
	st = s.stopped("breakpoint")
	if len(st.HitBreakpointIDs) != 1 || st.HitBreakpointIDs[0] != lbps[0].ID {
		t.Fatalf("hit breakpoints %v, want [%d]", st.HitBreakpointIDs, lbps[0].ID)
	}
	frames = s.at(thread, "sq", 3)
	if frames[1].Name != "add" || frames[1].Line != 5 || frames[2].Name != "main" || frames[2].Line != 7 {
		t.Fatalf("sq is not called from add from main: %+v", frames)
	}
	if x := s.scopes(frames[0].ID)["Locals"]["x"]; x != "2" {
		t.Fatalf("second sq's x = %q, want 2", x)
	}
	if b := s.scopes(frames[1].ID)["Locals"]["b"]; b != "6" {
		t.Fatalf("second add's b = %q, want 6", b)
	}

	s.request("setBreakpoints", map[string]any{"source": map[string]any{"path": program}, "breakpoints": []any{}})
	_, before := s.request("continue", map[string]any{"threadId": thread})
	exited, more := s.event("exited")
	for _, e := range append(before, more...) {
		if e.Event == "stopped" {
			t.Fatalf("stopped again: %s", e.Body)
		}
	}
	if code := decode[struct {
		ExitCode int `json:"exitCode"`
	}](t, exited.Body).ExitCode; code != 3+37+10 {
		t.Fatalf("exit code %d, want 50", code)
	}
	s.event("terminated")
	s.close()
}

func TestDAPInterpreterFallbackForAnotherTarget(t *testing.T) {
	dir := t.TempDir()
	program := filepath.Join(dir, "sq.hi")
	src := "module example::sq where\n" +
		"  total fn sq (x : Int) : Int\n" +
		"    = x * x\n" +
		"  total fn main : Int\n" +
		"    = sq 6 + 1\n"
	if err := os.WriteFile(program, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	s := startSession(t)
	s.request("initialize", map[string]any{"adapterID": "hilang"})
	s.event("initialized")
	resp, _ := s.request("launch", map[string]any{"program": program, "target": "wasm32-wasi"})
	info := decode[launchInfo](t, resp.Body)
	if info.Mode != "interpreter" || !strings.Contains(info.Reason, "wasm32-wasi") {
		t.Fatalf("launch for wasm32-wasi: %+v", info)
	}
	resp, _ = s.request("setBreakpoints", map[string]any{
		"source": map[string]any{"path": program}, "breakpoints": []map[string]any{{"line": 3}},
	})
	bps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	if len(bps) != 1 || !bps[0].Verified || bps[0].Line != 2 {
		t.Fatalf("breakpoint in sq's body not bound to sq's entry (line 2): %+v", bps)
	}
	s.request("configurationDone", nil)
	s.stopped("breakpoint")
	frames := s.stack(1)
	if len(frames) != 2 || frames[0].Name != "sq" || frames[1].Name != "main" {
		t.Fatalf("stack is not sq called from main: %+v", frames)
	}
	if x := s.scopes(frames[0].ID)["Locals"]["x"]; x != "6" {
		t.Fatalf("sq's argument x = %q, want 6", x)
	}
	s.request("continue", map[string]any{"threadId": 1})
	exited, _ := s.event("exited")
	if !strings.Contains(string(exited.Body), `"exitCode":37`) {
		t.Fatalf("program did not exit with 6*6+1: %s", exited.Body)
	}
	s.event("terminated")
	s.close()
}

// TestDAPNativeConditionsLogPointsAndAssignment debugs calls at opt 0
// with a conditional line breakpoint, a hit-counted function breakpoint
// and a log point, evaluates expressions over a frame and assigns a
// parameter, which changes the program's result.
func TestDAPNativeConditionsLogPointsAndAssignment(t *testing.T) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" && runtime.GOARCH != "arm64" {
		t.Skip("native debugging runs on x86-64 and AArch64 Linux hosts")
	}
	dir := t.TempDir()
	program := filepath.Join(dir, "calls.hi")
	if err := os.WriteFile(program, []byte(callsProgram), 0o644); err != nil {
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
	if info := decode[launchInfo](t, resp.Body); info.Mode != "native" {
		t.Fatalf("launch is not native: %+v", info)
	}
	resp, _ = s.request("setBreakpoints", map[string]any{
		"source": map[string]any{"path": program},
		"breakpoints": []map[string]any{
			{"line": 5, "condition": "b == 6"},
			{"line": 3, "logMessage": "sq of {x}"},
			{"line": 2, "condition": "x +"},
		},
	})
	lbps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	if len(lbps) != 3 || !lbps[0].Verified || !lbps[1].Verified || lbps[2].Verified || !strings.Contains(lbps[2].Message, "condition") {
		t.Fatalf("line breakpoints: %+v", lbps)
	}
	resp, _ = s.request("setFunctionBreakpoints", map[string]any{"breakpoints": []map[string]any{{"name": "sq", "hitCondition": "2"}}})
	fbps := decode[struct {
		Breakpoints []breakpoint `json:"breakpoints"`
	}](t, resp.Body).Breakpoints
	s.request("configurationDone", nil)

	// add 6 1 does not stop: b is 1. add 2 6 does.
	st := s.stopped("breakpoint")
	if len(st.HitBreakpointIDs) != 1 || st.HitBreakpointIDs[0] != lbps[0].ID {
		t.Fatalf("hit breakpoints %v, want [%d]", st.HitBreakpointIDs, lbps[0].ID)
	}
	thread := st.ThreadID
	frames := s.at(thread, "add", 5)
	for expr, want := range map[string]string{"b * 10 + 1": "61", "b == 6 && b > 5": "true", "if b > 3 then b else 0": "6"} {
		resp, _ := s.request("evaluate", map[string]any{"expression": expr, "frameId": frames[0].ID})
		if got := decode[struct{ Result string }](t, resp.Body).Result; got != want {
			t.Fatalf("evaluate %s = %s, want %s", expr, got, want)
		}
	}
	// main's n, recovered by unwinding, in the caller's frame.
	resp, _ = s.request("evaluate", map[string]any{"expression": "n - 4", "frameId": frames[1].ID})
	if got := decode[struct{ Result string }](t, resp.Body).Result; got != "2" {
		t.Fatalf("evaluate n - 4 in main = %s", got)
	}
	// b := b + 100: add 2 6 now returns 4 + 106.
	resp, _ = s.request("scopes", map[string]any{"frameId": frames[0].ID})
	var locals int
	for _, sc := range decode[struct{ Scopes []scope }](t, resp.Body).Scopes {
		if sc.Name == "Locals" {
			locals = sc.VariablesReference
		}
	}
	resp, _ = s.request("setVariable", map[string]any{"variablesReference": locals, "name": "b", "value": "b + 100"})
	if v := decode[struct{ Value string }](t, resp.Body); v.Value != "106" {
		t.Fatalf("setVariable b: %s", resp.Body)
	}
	if b := s.scopes(frames[0].ID)["Locals"]["b"]; b != "106" {
		t.Fatalf("b after the assignment: %s", b)
	}

	// The second call of sq (sq 2) is the function breakpoint's hit.
	s.request("continue", map[string]any{"threadId": thread})
	st = s.stopped("function breakpoint")
	if len(st.HitBreakpointIDs) != 1 || st.HitBreakpointIDs[0] != fbps[0].ID {
		t.Fatalf("hit breakpoints %v, want [%d]", st.HitBreakpointIDs, fbps[0].ID)
	}
	frames = s.at(thread, "sq", 3)
	if x := s.scopes(frames[0].ID)["Locals"]["x"]; x != "2" {
		t.Fatalf("second sq's x = %s", x)
	}

	_, before := s.request("continue", map[string]any{"threadId": thread})
	exited, more := s.event("exited")
	for _, e := range append(before, more...) {
		if e.Event == "stopped" {
			t.Fatalf("stopped again: %s", e.Body)
		}
	}
	if code := decode[struct {
		ExitCode int `json:"exitCode"`
	}](t, exited.Body).ExitCode; code != 3+37+110 {
		t.Fatalf("exit code %d, want 150", code)
	}
	if out := s.output("console"); !strings.Contains(out, "sq of 6\n") || !strings.Contains(out, "sq of 2\n") {
		t.Fatalf("log point output %q", out)
	}
	s.event("terminated")
	s.close()
}

// The reference interpreter applies the same rules at the source function
// calls it stops at, and assigns the parameters of the call it is parked
// at.
func TestDAPInterpreterConditionsAndAssignment(t *testing.T) {
	dir := t.TempDir()
	program := filepath.Join(dir, "sq.hi")
	src := "module example::sq where\n" +
		"  total fn sq (x : Int) : Int\n" +
		"    = x * x\n" +
		"  total fn main : Int\n" +
		"    = sq 6 + sq 3 + 1\n"
	if err := os.WriteFile(program, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	s := startSession(t)
	s.request("initialize", map[string]any{"adapterID": "hilang"})
	s.event("initialized")
	resp, _ := s.request("launch", map[string]any{"program": program, "target": "wasm32-wasi", "opt": 0})
	if info := decode[launchInfo](t, resp.Body); info.Mode != "interpreter" {
		t.Fatalf("launch for wasm32-wasi: %+v", info)
	}
	s.request("setBreakpoints", map[string]any{
		"source": map[string]any{"path": program}, "breakpoints": []map[string]any{{"line": 3, "condition": "x < 5"}},
	})
	s.request("configurationDone", nil)
	s.stopped("breakpoint")
	frames := s.stack(1)
	resp, _ = s.request("evaluate", map[string]any{"expression": "x * 2", "frameId": frames[0].ID})
	if got := decode[struct{ Result string }](t, resp.Body).Result; got != "6" {
		t.Fatalf("evaluate x * 2 = %s", got)
	}
	resp, _ = s.request("scopes", map[string]any{"frameId": frames[0].ID})
	var locals int
	for _, sc := range decode[struct{ Scopes []scope }](t, resp.Body).Scopes {
		if sc.Name == "Locals" {
			locals = sc.VariablesReference
		}
	}
	s.request("setVariable", map[string]any{"variablesReference": locals, "name": "x", "value": "10"})
	s.request("continue", map[string]any{"threadId": 1})
	exited, _ := s.event("exited")
	if !strings.Contains(string(exited.Body), `"exitCode":137`) {
		t.Fatalf("program did not exit with 6*6+10*10+1: %s", exited.Body)
	}
	s.event("terminated")
	s.close()
}
