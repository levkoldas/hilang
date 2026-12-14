// Package dap implements the Debug Adapter Protocol adapter hidap.
//
// A program the host can run is debugged natively: hidap compiles a HILANG
// source (or takes a compiled ELF executable), runs it under ptrace, and
// reads its DWARF 5 debug information and .eh_frame call frame
// information. Breakpoints are int3 instructions at the addresses the line
// table gives for a line or at a function's entry; stepping single-steps
// the machine code using the line table and the call frame information;
// variables are read from the registers and stack slots their location
// lists name. The HILANG scopes (proof obligations, effect row, grade,
// regions) come from the manifest embedded in the binary.
//
// A program for a target the host cannot run (Wasm, another ISA, a
// freestanding image) runs under the backend's reference interpreter,
// which stops at source function calls only; the launch response says
// which mode a session uses and why.
package dap

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"strconv"
	"strings"
	"sync"
)

// Options configures the adapter transport.
type Options struct {
	Stdio bool
	Port  int
}

// message is a DAP protocol message; requests carry their parameters in
// arguments.
type message struct {
	Seq       int             `json:"seq"`
	Type      string          `json:"type"`
	Command   string          `json:"command,omitempty"`
	Event     string          `json:"event,omitempty"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
}

type response struct {
	Seq        int    `json:"seq"`
	Type       string `json:"type"`
	RequestSeq int    `json:"request_seq"`
	Success    bool   `json:"success"`
	Command    string `json:"command"`
	Message    string `json:"message,omitempty"`
	Body       any    `json:"body,omitempty"`
}

type event struct {
	Seq   int    `json:"seq"`
	Type  string `json:"type"`
	Event string `json:"event"`
	Body  any    `json:"body,omitempty"`
}

type breakpoint struct {
	ID       int    `json:"id"`
	Verified bool   `json:"verified"`
	Line     int    `json:"line,omitempty"`
	Message  string `json:"message,omitempty"`
	Source   any    `json:"source,omitempty"`
}

type stackFrame struct {
	ID               int    `json:"id"`
	Name             string `json:"name"`
	Source           any    `json:"source,omitempty"`
	Line             int    `json:"line"`
	Column           int    `json:"column"`
	PresentationHint string `json:"presentationHint,omitempty"`
}

type scope struct {
	Name               string `json:"name"`
	PresentationHint   string `json:"presentationHint"`
	VariablesReference int    `json:"variablesReference"`
	Expensive          bool   `json:"expensive"`
}

type variable struct {
	Name               string `json:"name"`
	Value              string `json:"value"`
	Type               string `json:"type,omitempty"`
	VariablesReference int    `json:"variablesReference"`
}

type threadInfo struct {
	ID   int    `json:"id"`
	Name string `json:"name"`
}

type scopeGroup struct {
	name, hint string
	vars       []variable
}

type stepMode int

const (
	modeStart stepMode = iota
	modeContinue
	modeNext
	modeStepIn
	modeStepOut
)

// session is one launched program.
type session interface {
	// setBreakpoints replaces the line breakpoints of a source file.
	setBreakpoints(path string, lines []int) []breakpoint
	// setFunctionBreakpoints replaces the function breakpoints.
	setFunctionBreakpoints(names []string) []breakpoint
	// resume runs thread in mode until the program stops or ends.
	resume(mode stepMode, thread int) stopState
	// pause stops a running program.
	pause() error
	threads() []threadInfo
	stackTrace(thread int) ([]stackFrame, error)
	scopes(frame int) ([]scopeGroup, error)
	evaluate(frame int, expr string) (string, error)
	// stop ends the session and the program.
	stop()
}

// stopState is a stop of the program: a pause with its reason, or the end.
type stopState struct {
	reason      string
	thread      int
	description string
	hits        []int
	done        *exitState
}

// exitState is how a run ended.
type exitState struct {
	// output is what the run printed, for a session that does not forward
	// the program's output while it runs.
	output []outputEvent
	// code is the exit status, or -1 when the program did not exit.
	code int
}

type outputEvent struct{ category, text string }

// Adapter is a stateful DAP session.
type Adapter struct {
	opt Options

	wmu  sync.Mutex // serializes writes to out
	out  *bufio.Writer
	seq  int
	werr error // the first write error, which ends the connection

	mu      sync.Mutex
	sess    session
	running bool
	resumes sync.WaitGroup
	refs    map[int][]variable
	nextRef int
}

// New creates an adapter with the given transport options.
func New(opt Options) (*Adapter, error) {
	if !opt.Stdio && opt.Port <= 0 {
		return nil, fmt.Errorf("hidap requires --stdio or --port")
	}
	if opt.Port < 0 || opt.Port > 65535 {
		return nil, fmt.Errorf("invalid port %d", opt.Port)
	}
	return &Adapter{opt: opt, refs: map[int][]variable{}, nextRef: 1}, nil
}

// Serve handles messages until disconnect or EOF.
func (a *Adapter) Serve(in io.Reader, out io.Writer) error {
	if !a.opt.Stdio {
		ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", a.opt.Port))
		if err != nil {
			return err
		}
		defer ln.Close()
		for {
			conn, err := ln.Accept()
			if err != nil {
				return err
			}
			err = a.serveConn(conn, conn)
			conn.Close()
			if err != nil && err != io.EOF {
				return err
			}
		}
	}
	return a.serveConn(in, out)
}

// reset ends the launched program, if any, once its pending stop reports
// are written; it reports whether a run was in flight, whose report then
// ended with the program's termination.
func (a *Adapter) reset() bool {
	a.mu.Lock()
	s, running := a.sess, a.running
	a.sess = nil
	a.refs = map[int][]variable{}
	a.nextRef = 1
	a.mu.Unlock()
	if s != nil {
		s.stop()
	}
	a.resumes.Wait()
	return running
}

func (a *Adapter) serveConn(in io.Reader, out io.Writer) error {
	r := bufio.NewReader(in)
	a.wmu.Lock()
	a.out, a.werr = bufio.NewWriter(out), nil
	a.wmu.Unlock()
	defer a.reset()
	for {
		msg, err := readMessage(r)
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		if msg.Type != "request" {
			continue
		}
		stop, err := a.handle(msg)
		if err != nil {
			return err
		}
		if err := a.writeErr(); err != nil {
			return err
		}
		if stop {
			return nil
		}
	}
}

func readMessage(r *bufio.Reader) (message, error) {
	var m message
	length := -1
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return m, err
		}
		line = strings.TrimRight(line, "\r\n")
		if line == "" {
			break
		}
		if strings.HasPrefix(strings.ToLower(line), "content-length:") {
			n, err := strconv.Atoi(strings.TrimSpace(line[len("content-length:"):]))
			if err != nil {
				return m, fmt.Errorf("invalid Content-Length: %q", line)
			}
			length = n
		}
	}
	if length < 0 {
		return m, fmt.Errorf("missing Content-Length")
	}
	buf := make([]byte, length)
	if _, err := io.ReadFull(r, buf); err != nil {
		return m, err
	}
	if err := json.Unmarshal(buf, &m); err != nil {
		return m, err
	}
	return m, nil
}

// send writes one message and flushes it: events come from the request
// loop, the program's output forwarders and the runs in flight. A write
// error is kept and ends the connection at the next request.
func (a *Adapter) send(v any) error {
	a.wmu.Lock()
	defer a.wmu.Unlock()
	if a.werr != nil {
		return a.werr
	}
	a.seq++
	switch x := v.(type) {
	case response:
		x.Seq = a.seq
		v = x
	case event:
		x.Seq = a.seq
		v = x
	}
	if err := writeFrame(a.out, v); err != nil {
		a.werr = err
		return err
	}
	a.werr = a.out.Flush()
	return a.werr
}

func (a *Adapter) writeErr() error {
	a.wmu.Lock()
	defer a.wmu.Unlock()
	return a.werr
}

func writeFrame(w io.Writer, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "Content-Length: %d\r\n\r\n", len(b)); err != nil {
		return err
	}
	_, err = w.Write(b)
	return err
}

func (a *Adapter) respond(m message, body any, errText string) error {
	return a.send(response{
		Type: "response", RequestSeq: m.Seq, Success: errText == "",
		Command: m.Command, Message: errText, Body: body,
	})
}

func (a *Adapter) emit(name string, body any) error {
	return a.send(event{Type: "event", Event: name, Body: body})
}

// output sends program or adapter output from outside the request loop;
// send keeps a write error for the loop to return.
func (a *Adapter) output(category, text string) {
	a.emit("output", map[string]any{"category": category, "output": text})
}

// arguments decodes a request's arguments into v; a request without
// arguments leaves v zero.
func arguments(m message, v any) error {
	if len(m.Arguments) == 0 {
		return nil
	}
	if err := json.Unmarshal(m.Arguments, v); err != nil {
		return fmt.Errorf("%s arguments: %w", m.Command, err)
	}
	return nil
}

// stopped is the launched session if the program is stopped.
func (a *Adapter) stopped() (session, string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	switch {
	case a.sess == nil:
		return nil, "no program is running"
	case a.running:
		return nil, "the program is running"
	}
	return a.sess, ""
}

func (a *Adapter) handle(m message) (bool, error) {
	switch m.Command {
	case "initialize":
		body := map[string]any{
			"supportsConfigurationDoneRequest": true,
			"supportsFunctionBreakpoints":      true,
			"supportsEvaluateForHovers":        true,
			"supportsTerminateRequest":         true,
			"exceptionBreakpointFilters":       []any{},
		}
		if err := a.respond(m, body, ""); err != nil {
			return false, err
		}
		return false, a.emit("initialized", nil)
	case "launch":
		var p launchArgs
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		a.reset()
		s, info, err := launch(p, a.output)
		if err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		a.mu.Lock()
		a.sess = s
		a.mu.Unlock()
		if err := a.respond(m, info, ""); err != nil {
			return false, err
		}
		return false, a.emit("output", map[string]any{"category": "console", "output": info.describe()})
	case "setBreakpoints":
		var p struct {
			Source struct {
				Path string `json:"path"`
			} `json:"source"`
			Breakpoints []struct {
				Line int `json:"line"`
			} `json:"breakpoints"`
		}
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		s, why := a.stopped()
		if s == nil {
			return false, a.respond(m, nil, why)
		}
		lines := make([]int, len(p.Breakpoints))
		for i, bp := range p.Breakpoints {
			lines[i] = bp.Line
		}
		return false, a.respond(m, map[string]any{"breakpoints": s.setBreakpoints(p.Source.Path, lines)}, "")
	case "setFunctionBreakpoints":
		var p struct {
			Breakpoints []struct {
				Name string `json:"name"`
			} `json:"breakpoints"`
		}
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		s, why := a.stopped()
		if s == nil {
			return false, a.respond(m, nil, why)
		}
		names := make([]string, len(p.Breakpoints))
		for i, bp := range p.Breakpoints {
			names[i] = bp.Name
		}
		return false, a.respond(m, map[string]any{"breakpoints": s.setFunctionBreakpoints(names)}, "")
	case "setExceptionBreakpoints":
		return false, a.respond(m, map[string]any{"breakpoints": []any{}}, "")
	case "configurationDone":
		return false, a.resume(m, modeStart, 0)
	case "threads":
		a.mu.Lock()
		s := a.sess
		a.mu.Unlock()
		threads := []threadInfo{}
		if s != nil {
			threads = s.threads()
		}
		return false, a.respond(m, map[string]any{"threads": threads}, "")
	case "stackTrace":
		var p struct {
			ThreadID int `json:"threadId"`
		}
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		s, why := a.stopped()
		if s == nil {
			return false, a.respond(m, nil, why)
		}
		frames, err := s.stackTrace(p.ThreadID)
		if err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		return false, a.respond(m, map[string]any{"stackFrames": frames, "totalFrames": len(frames)}, "")
	case "scopes":
		var p struct {
			FrameID int `json:"frameId"`
		}
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		s, why := a.stopped()
		if s == nil {
			return false, a.respond(m, nil, why)
		}
		groups, err := s.scopes(p.FrameID)
		if err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		a.mu.Lock()
		scopes := make([]scope, 0, len(groups))
		for _, g := range groups {
			ref := a.nextRef
			a.nextRef++
			a.refs[ref] = g.vars
			scopes = append(scopes, scope{Name: g.name, PresentationHint: g.hint, VariablesReference: ref})
		}
		a.mu.Unlock()
		return false, a.respond(m, map[string]any{"scopes": scopes}, "")
	case "variables":
		var p struct {
			VariablesReference int `json:"variablesReference"`
		}
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		a.mu.Lock()
		vars, ok := a.refs[p.VariablesReference]
		a.mu.Unlock()
		if !ok {
			return false, a.respond(m, nil, fmt.Sprintf("unknown variables reference %d", p.VariablesReference))
		}
		if vars == nil {
			vars = []variable{}
		}
		return false, a.respond(m, map[string]any{"variables": vars}, "")
	case "continue", "next", "stepIn", "stepOut":
		var p struct {
			ThreadID int `json:"threadId"`
		}
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		return false, a.resume(m, map[string]stepMode{
			"continue": modeContinue, "next": modeNext, "stepIn": modeStepIn, "stepOut": modeStepOut,
		}[m.Command], p.ThreadID)
	case "pause":
		a.mu.Lock()
		s, running := a.sess, a.running
		a.mu.Unlock()
		switch {
		case s == nil:
			return false, a.respond(m, nil, "no program is running")
		case !running:
			return false, a.respond(m, nil, "the program is not running")
		}
		if err := s.pause(); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		return false, a.respond(m, nil, "")
	case "evaluate":
		var p struct {
			Expression string `json:"expression"`
			FrameID    int    `json:"frameId"`
		}
		if err := arguments(m, &p); err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		s, why := a.stopped()
		if s == nil {
			return false, a.respond(m, nil, why)
		}
		value, err := s.evaluate(p.FrameID, strings.TrimSpace(p.Expression))
		if err != nil {
			return false, a.respond(m, nil, err.Error())
		}
		return false, a.respond(m, map[string]any{"result": value, "variablesReference": 0}, "")
	case "disconnect":
		a.reset()
		return true, a.respond(m, nil, "")
	case "terminate":
		reported := a.reset()
		if err := a.respond(m, nil, ""); err != nil || reported {
			return false, err
		}
		return false, a.emit("terminated", nil)
	default:
		return false, a.respond(m, nil, "unsupported command: "+m.Command)
	}
}

// resume answers a run request and lets the program run in mode; the
// stop, or the program's end, is reported when it happens, so pause and
// disconnect requests are served meanwhile.
func (a *Adapter) resume(m message, mode stepMode, thread int) error {
	s, why := a.stopped()
	if s == nil {
		return a.respond(m, nil, why)
	}
	a.mu.Lock()
	a.running = true
	a.refs = map[int][]variable{}
	a.nextRef = 1
	a.resumes.Add(1)
	a.mu.Unlock()
	var body any
	if mode != modeStart {
		body = map[string]any{"allThreadsContinued": true}
	}
	if err := a.respond(m, body, ""); err != nil {
		a.mu.Lock()
		a.running = false
		a.mu.Unlock()
		a.resumes.Done()
		return err
	}
	go func() {
		defer a.resumes.Done()
		st := s.resume(mode, thread)
		a.mu.Lock()
		a.running = false
		a.mu.Unlock()
		a.report(st)
	}()
	return nil
}

// report sends a stop, or the program's output, exit and termination; it
// runs outside the request loop, which returns any write error.
func (a *Adapter) report(st stopState) {
	if st.done == nil {
		body := map[string]any{"reason": st.reason, "threadId": st.thread, "allThreadsStopped": true}
		if st.description != "" {
			body["description"] = st.description
			body["text"] = st.description
		}
		if len(st.hits) > 0 {
			body["hitBreakpointIds"] = st.hits
		}
		a.emit("stopped", body)
		return
	}
	for _, o := range st.done.output {
		a.output(o.category, o.text)
	}
	if st.done.code >= 0 {
		a.emit("exited", map[string]any{"exitCode": st.done.code})
	}
	a.emit("terminated", nil)
}
