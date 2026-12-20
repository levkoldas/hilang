package toolkit

import (
	"bufio"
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

// dapReplyTimeout bounds the wait for each message from hidap: a session
// that stops answering fails the test instead of blocking the suite.
const dapReplyTimeout = 2 * time.Minute

// dapClient speaks the Debug Adapter Protocol to a hidap process's
// stdin and stdout.
type dapClient struct {
	t    *testing.T
	in   io.WriteCloser
	msgs chan dapMessage
	errs chan error
	seq  int
}

type dapMessage struct {
	Type       string          `json:"type"`
	Command    string          `json:"command"`
	Event      string          `json:"event"`
	RequestSeq int             `json:"request_seq"`
	Success    bool            `json:"success"`
	Message    string          `json:"message"`
	Body       json.RawMessage `json:"body"`
}

// receive reads hidap's messages on their own goroutine, as an editor
// does, so hidap never blocks writing an event.
func (c *dapClient) receive(r *bufio.Reader) {
	for {
		n := -1
		for {
			line, err := r.ReadString('\n')
			if err != nil {
				c.errs <- err
				return
			}
			line = strings.TrimRight(line, "\r\n")
			if line == "" {
				break
			}
			if _, err := fmt.Sscanf(line, "Content-Length: %d", &n); err != nil {
				c.errs <- fmt.Errorf("header %q: %w", line, err)
				return
			}
		}
		b := make([]byte, n)
		if _, err := io.ReadFull(r, b); err != nil {
			c.errs <- err
			return
		}
		var m dapMessage
		if err := json.Unmarshal(b, &m); err != nil {
			c.errs <- err
			return
		}
		c.msgs <- m
	}
}

func (c *dapClient) read() dapMessage {
	c.t.Helper()
	select {
	case m := <-c.msgs:
		return m
	case <-time.After(dapReplyTimeout):
		c.t.Fatalf("hidap sent nothing for %v", dapReplyTimeout)
	case err := <-c.errs:
		// Messages read before the error come first.
		select {
		case m := <-c.msgs:
			c.errs <- err
			return m
		default:
			c.t.Fatal(err)
		}
	}
	return dapMessage{}
}

func (c *dapClient) request(command string, args any) dapMessage {
	c.t.Helper()
	c.seq++
	b, err := json.Marshal(map[string]any{"seq": c.seq, "type": "request", "command": command, "arguments": args})
	if err != nil {
		c.t.Fatal(err)
	}
	if _, err := fmt.Fprintf(c.in, "Content-Length: %d\r\n\r\n%s", len(b), b); err != nil {
		c.t.Fatal(err)
	}
	for {
		m := c.read()
		if m.Type == "response" && m.RequestSeq == c.seq {
			if !m.Success {
				c.t.Fatalf("%s: %s", command, m.Message)
			}
			return m
		}
	}
}

func (c *dapClient) event(name string) dapMessage {
	c.t.Helper()
	for {
		if m := c.read(); m.Type == "event" && m.Event == name {
			return m
		}
	}
}

func TestHydapDAPDebugsTheNativeProgram(t *testing.T) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" && runtime.GOARCH != "arm64" {
		t.Skip("native debugging runs on x86-64 and AArch64 Linux hosts")
	}
	dir := t.TempDir()
	program := filepath.Join(dir, "sq.hi")
	src := "module example::sq where\n" +
		"  total fn sq (x : Int) : Int\n" +
		"    = x * x\n" +
		"  total fn main (n : Int) : Int\n" +
		"    = sq n + 1\n"
	if err := os.WriteFile(program, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd, ok := Lookup("hidap")
	if !ok {
		t.Fatal("hidap is not registered")
	}
	flags, err := ParseFlags(append(commonOptions(), cmd.Options...), []string{"--stdio"})
	if err != nil {
		t.Fatal(err)
	}
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	// A failed test ends the session: hidap ends the program at the end
	// of its input.
	t.Cleanup(func() { inW.Close() })
	ctx := &Context{Tool: "hidap", Flags: flags, Stdin: inR, Stdout: outW, Stderr: io.Discard, Dir: dir}
	type result struct {
		code int
		err  error
	}
	done := make(chan result, 1)
	go func() {
		code, err := invoke(cmd, ctx)
		outW.Close()
		done <- result{code, err}
	}()
	c := &dapClient{t: t, in: inW, msgs: make(chan dapMessage, 1024), errs: make(chan error, 1)}
	go c.receive(bufio.NewReader(outR))

	c.request("initialize", map[string]any{"adapterID": "hilang"})
	c.event("initialized")
	launch := c.request("launch", map[string]any{"program": program, "args": []string{"5"}})
	if !strings.Contains(string(launch.Body), `"mode":"native"`) {
		t.Fatalf("launch: %s", launch.Body)
	}
	c.request("setFunctionBreakpoints", map[string]any{"breakpoints": []map[string]any{{"name": "sq"}}})
	c.request("configurationDone", nil)
	stopped := c.event("stopped")
	if !strings.Contains(string(stopped.Body), `"reason":"function breakpoint"`) {
		t.Fatalf("stopped: %s", stopped.Body)
	}
	trace := c.request("stackTrace", map[string]any{"threadId": 0})
	var frames struct {
		StackFrames []struct {
			ID   int    `json:"id"`
			Name string `json:"name"`
			Line int    `json:"line"`
		} `json:"stackFrames"`
	}
	if err := json.Unmarshal(trace.Body, &frames); err != nil {
		t.Fatal(err)
	}
	if len(frames.StackFrames) == 0 || frames.StackFrames[0].Name != "sq" || frames.StackFrames[0].Line != 3 {
		t.Fatalf("stack: %s", trace.Body)
	}
	value := c.request("evaluate", map[string]any{"expression": "x", "frameId": frames.StackFrames[0].ID})
	if !strings.Contains(string(value.Body), `"result":"5"`) {
		t.Fatalf("x: %s", value.Body)
	}
	c.request("continue", map[string]any{"threadId": 0})
	exited := c.event("exited")
	if !strings.Contains(string(exited.Body), `"exitCode":26`) {
		t.Fatalf("exit: %s", exited.Body)
	}
	c.event("terminated")
	c.request("disconnect", nil)
	inW.Close()
	if err := <-c.errs; err != io.EOF {
		t.Fatalf("output after the protocol stream: %v", err)
	}
	if len(c.msgs) != 0 {
		t.Fatalf("message after disconnect: %+v", <-c.msgs)
	}
	if r := <-done; r.err != nil || r.code != ExitOK {
		t.Fatalf("hidap exited %d: %v", r.code, r.err)
	}
}
