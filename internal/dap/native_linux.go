//go:build linux && (amd64 || arm64)

package dap

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"golang.org/x/sys/unix"

	"hilang/internal/core"
)

// nativeLaunch starts a native debug session; nil on hosts without one.
var nativeLaunch = launchNative

// atEntry is the auxiliary vector key of the program's entry point.
const atEntry = 9

// tracer runs every ptrace request on one goroutine locked to its OS
// thread: Linux accepts ptrace requests only from the thread that
// started the tracee. The goroutine never unlocks, so the thread ends
// with it.
type tracer struct{ reqs chan func() }

func newTracer() *tracer {
	t := &tracer{reqs: make(chan func())}
	go func() {
		runtime.LockOSThread()
		for f := range t.reqs {
			f()
		}
	}()
	return t
}

// do runs f on the tracer thread and waits for it.
func (t *tracer) do(f func()) {
	done := make(chan struct{})
	t.reqs <- func() { f(); close(done) }
	<-done
}

func (t *tracer) close() { close(t.reqs) }

// thread is one traced thread of the program.
type thread struct {
	tid      int
	sig      syscall.Signal // signal delivered when the thread resumes
	atBP     bool           // stopped on a breakpoint it reported: resumes over it
	running  bool
	stepping bool
	newborn  bool // its initial SIGSTOP is not yet seen
	stopSent bool
}

// site is a breakpoint instruction (trapInstr) patched over the start of
// an instruction.
type site struct {
	orig  []byte
	users map[int]bool // user breakpoint ids
	temps int          // stepping's temporary breakpoints
}

type evKind int

const (
	evNone      evKind = iota
	evStep             // a single step completed
	evBreak            // a breakpoint was hit; pc is back at its address
	evSignal           // a fault signal arrived; it is delivered on resume
	evPause            // a SIGSTOP (pause request) stopped the thread
	evExit             // the program ended
	evClone            // a thread was created
	evNewborn          // a new thread reported its initial stop
	evThreadEnd        // a thread other than the leader ended
	evDeliver          // a signal to deliver without stopping
)

type stopEvent struct {
	kind   evKind
	tid    int
	addr   uint64
	sig    syscall.Signal
	status unix.WaitStatus
}

// frameRef names a frame of the current stop for scopes and evaluate:
// physical frame f's function, or the inlined call in its code that call
// names, at the source position file:line:col (line 0 when unknown).
type frameRef struct {
	tid       int
	f         frame
	call      *inlinedCall
	name      string
	file      string
	line, col int
}

// nativeSession debugs a program running natively under ptrace.
type nativeSession struct {
	prog    *program
	hi      *hiModule
	tr      *tracer
	proc    *os.Process
	pid     int
	bias    uint64
	cleanup func() error
	output  func(category, text string)
	readers sync.WaitGroup
	paused  atomic.Bool
	ending  atomic.Bool // stop is ending the program
	once    sync.Once

	tmu  sync.Mutex
	tids []int // the threads, readable while the program runs

	// State owned by the tracer thread.
	live    map[int]*thread
	sites   map[uint64]*site
	lineBps map[string][]int // source path → breakpoint ids
	bpAddrs map[int][]uint64
	funcBps map[int]string // function breakpoint ids → function names
	// hidden counts, per stopped thread, the innermost inlined calls whose
	// entry it is stopped at and that it shows as not entered yet: stopped
	// at the call in the caller's frame, as stepIn enters them one by one.
	hidden      map[int]int
	nextID      int
	cur         int
	stopOnEntry bool
	frameRefs   []frameRef
	unwound     map[int][]frame
	done        *exitState
}

func launchNative(cfg nativeConfig) (session, int, error) {
	n := &nativeSession{
		prog: cfg.prog, hi: cfg.hi, cleanup: cfg.cleanup, output: cfg.output, stopOnEntry: cfg.stopOnEntry,
		live: map[int]*thread{}, sites: map[uint64]*site{}, lineBps: map[string][]int{},
		bpAddrs: map[int][]uint64{}, funcBps: map[int]string{}, hidden: map[int]int{},
	}
	n.tr = newTracer()
	var err error
	n.tr.do(func() { err = n.start(cfg) })
	if err != nil {
		n.tr.close()
		return nil, 0, fmt.Errorf("launch: %s: %w", cfg.exe, err)
	}
	return n, n.pid, nil
}

// start runs the program stopped at its first instruction and forwards
// its output.
func (n *nativeSession) start(cfg nativeConfig) error {
	outR, outW, err := os.Pipe()
	if err != nil {
		return err
	}
	errR, errW, err := os.Pipe()
	if err != nil {
		return errors.Join(err, outR.Close(), outW.Close())
	}
	cmd := exec.Command(cfg.exe, cfg.args...)
	cmd.Dir = cfg.dir
	cmd.Stdout, cmd.Stderr = outW, errW
	cmd.SysProcAttr = &syscall.SysProcAttr{Ptrace: true}
	startErr := cmd.Start()
	if err := errors.Join(outW.Close(), errW.Close()); err != nil || startErr != nil {
		return errors.Join(startErr, err, outR.Close(), errR.Close())
	}
	n.proc, n.pid = cmd.Process, cmd.Process.Pid
	n.readers.Add(2)
	go n.forward(outR, "stdout")
	go n.forward(errR, "stderr")
	_, ws, err := n.wait(n.pid)
	if err != nil {
		return n.abort(err)
	}
	if !ws.Stopped() || ws.StopSignal() != syscall.SIGTRAP {
		return n.abort(fmt.Errorf("the program did not stop at exec (status %#x)", uint32(ws)))
	}
	if err := unix.PtraceSetOptions(n.pid, unix.PTRACE_O_TRACECLONE|unix.PTRACE_O_EXITKILL); err != nil {
		return n.abort(err)
	}
	n.live[n.pid] = &thread{tid: n.pid}
	n.cur = n.pid
	n.publishThreads()
	entry, err := auxEntry(n.pid)
	if err != nil {
		return n.abort(err)
	}
	n.bias = entry - n.prog.entry
	return nil
}

// abort ends a program that failed to start under the debugger.
func (n *nativeSession) abort(cause error) error {
	err := n.proc.Kill()
	if errors.Is(err, os.ErrProcessDone) {
		err = nil
	}
	var ws unix.WaitStatus
	_, werr := unix.Wait4(n.pid, &ws, unix.WALL, nil)
	if errors.Is(werr, unix.ECHILD) {
		werr = nil
	}
	n.readers.Wait()
	return errors.Join(cause, err, werr, n.proc.Release())
}

// forward sends what the program writes to a pipe as output events.
func (n *nativeSession) forward(r *os.File, category string) {
	defer n.readers.Done()
	buf := make([]byte, 4096)
	for {
		k, err := r.Read(buf)
		if k > 0 {
			n.output(category, string(buf[:k]))
		}
		if err != nil {
			if !errors.Is(err, io.EOF) {
				n.output("stderr", fmt.Sprintf("hidap: reading the program's %s: %v\n", category, err))
			}
			if err := r.Close(); err != nil {
				n.output("stderr", fmt.Sprintf("hidap: closing the program's %s: %v\n", category, err))
			}
			return
		}
	}
}

// auxEntry is the runtime address of the program's entry point.
func auxEntry(pid int) (uint64, error) {
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/auxv")
	if err != nil {
		return 0, err
	}
	for i := 0; i+16 <= len(data); i += 16 {
		if binary.LittleEndian.Uint64(data[i:]) == atEntry {
			return binary.LittleEndian.Uint64(data[i+8:]), nil
		}
	}
	return 0, errors.New("the program's auxiliary vector has no entry point")
}

func (n *nativeSession) publishThreads() {
	tids := make([]int, 0, len(n.live))
	for tid := range n.live {
		tids = append(tids, tid)
	}
	slices.Sort(tids)
	n.tmu.Lock()
	n.tids = tids
	n.tmu.Unlock()
}

func (n *nativeSession) threads() []threadInfo {
	n.tmu.Lock()
	defer n.tmu.Unlock()
	out := make([]threadInfo, 0, len(n.tids))
	for _, tid := range n.tids {
		name := "thread " + strconv.Itoa(tid)
		if tid == n.pid {
			name = "main"
		}
		out = append(out, threadInfo{ID: tid, Name: name})
	}
	return out
}

func (n *nativeSession) sortedThreads() []*thread {
	out := make([]*thread, 0, len(n.live))
	for _, t := range n.live {
		out = append(out, t)
	}
	slices.SortFunc(out, func(a, b *thread) int { return a.tid - b.tid })
	return out
}

// memTid is a stopped thread through which memory is read and written.
func (n *nativeSession) memTid() int {
	if t, ok := n.live[n.cur]; ok && !t.running {
		return t.tid
	}
	for _, t := range n.sortedThreads() {
		if !t.running {
			return t.tid
		}
	}
	return n.pid
}

func (n *nativeSession) peek(addr uint64, out []byte) error {
	k, err := unix.PtracePeekData(n.memTid(), uintptr(addr), out)
	if err != nil {
		return fmt.Errorf("reading %#x: %w", addr, err)
	}
	if k != len(out) {
		return fmt.Errorf("reading %#x: short read", addr)
	}
	return nil
}

func (n *nativeSession) poke(addr uint64, data []byte) error {
	k, err := unix.PtracePokeData(n.memTid(), uintptr(addr), data)
	if err != nil {
		return fmt.Errorf("writing %#x: %w", addr, err)
	}
	if k != len(data) {
		return fmt.Errorf("writing %#x: short write", addr)
	}
	return nil
}

func (n *nativeSession) word(addr uint64) (uint64, error) {
	var b [8]byte
	if err := n.peek(addr, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

// code reads program code, without the breakpoint instructions.
func (n *nativeSession) code(addr uint64, out []byte) error {
	if err := n.peek(addr, out); err != nil {
		return err
	}
	end := addr + uint64(len(out))
	for at, s := range n.sites {
		for j, b := range s.orig {
			if p := at + uint64(j); p >= addr && p < end {
				out[p-addr] = b
			}
		}
	}
	return nil
}

func (n *nativeSession) regs(tid int) (unix.PtraceRegs, error) {
	var r unix.PtraceRegs
	if err := unix.PtraceGetRegs(tid, &r); err != nil {
		return r, fmt.Errorf("registers of thread %d: %w", tid, err)
	}
	return r, nil
}

func (n *nativeSession) pc(tid int) (uint64, error) {
	r, err := n.regs(tid)
	return pcOf(&r), err
}

func (n *nativeSession) setPC(tid int, pc uint64) error {
	r, err := n.regs(tid)
	if err != nil {
		return err
	}
	*regField(&r, n.prog.abi.pc) = pc
	if err := unix.PtraceSetRegs(tid, &r); err != nil {
		return fmt.Errorf("setting the pc of thread %d: %w", tid, err)
	}
	return nil
}

func siginfoCode(tid int) (int32, error) {
	var si unix.Siginfo
	if _, _, e := unix.Syscall6(unix.SYS_PTRACE, unix.PTRACE_GETSIGINFO, uintptr(tid), 0, uintptr(unsafe.Pointer(&si)), 0, 0); e != 0 {
		return 0, fmt.Errorf("signal information of thread %d: %w", tid, e)
	}
	return si.Code, nil
}

// insert patches a breakpoint instruction at addr, or returns the site
// already there.
func (n *nativeSession) insert(addr uint64) (*site, error) {
	if s, ok := n.sites[addr]; ok {
		return s, nil
	}
	orig := make([]byte, len(trapInstr))
	if err := n.peek(addr, orig); err != nil {
		return nil, err
	}
	if err := n.poke(addr, trapInstr); err != nil {
		return nil, err
	}
	s := &site{orig: orig, users: map[int]bool{}}
	n.sites[addr] = s
	return s, nil
}

// release restores the instruction at addr once no breakpoint uses it.
func (n *nativeSession) release(addr uint64) error {
	s, ok := n.sites[addr]
	if !ok || len(s.users) > 0 || s.temps > 0 {
		return nil
	}
	delete(n.sites, addr)
	return n.poke(addr, s.orig)
}

// resumeThread lets a stopped thread run or execute one instruction,
// delivering its pending signal.
func (n *nativeSession) resumeThread(t *thread, step bool) error {
	req := unix.PTRACE_CONT
	if step {
		req = unix.PTRACE_SINGLESTEP
	}
	sig := t.sig
	t.sig = 0
	if _, _, e := unix.Syscall6(unix.SYS_PTRACE, uintptr(req), uintptr(t.tid), 0, uintptr(sig), 0, 0); e != 0 {
		return fmt.Errorf("resuming thread %d: %w", t.tid, e)
	}
	t.running, t.stepping = true, step
	return nil
}

// observe classifies a wait status of thread tid.
func (n *nativeSession) observe(tid int, ws unix.WaitStatus) (stopEvent, error) {
	t := n.live[tid]
	if t == nil {
		// A new thread whose initial stop arrived before its clone event.
		t = &thread{tid: tid, newborn: true}
		n.live[tid] = t
		n.publishThreads()
	}
	t.running = false
	stepping := t.stepping
	t.stepping = false
	ev := stopEvent{tid: tid}
	switch {
	case ws.Exited() || ws.Signaled():
		delete(n.live, tid)
		n.publishThreads()
		if tid == n.pid {
			ev.kind, ev.status = evExit, ws
			return ev, nil
		}
		ev.kind = evThreadEnd
		return ev, nil
	case !ws.Stopped():
		return ev, fmt.Errorf("thread %d: unexpected wait status %#x", tid, uint32(ws))
	}
	sig := ws.StopSignal()
	switch {
	case sig == syscall.SIGTRAP && ws.TrapCause() == unix.PTRACE_EVENT_CLONE:
		msg, err := unix.PtraceGetEventMsg(tid)
		if err != nil {
			return ev, fmt.Errorf("thread %d: clone event: %w", tid, err)
		}
		if _, ok := n.live[int(msg)]; !ok {
			n.live[int(msg)] = &thread{tid: int(msg), newborn: true, running: true}
			n.publishThreads()
		}
		t.stepping = stepping
		ev.kind = evClone
		return ev, nil
	case t.newborn && sig == syscall.SIGSTOP:
		t.newborn = false
		ev.kind = evNewborn
		return ev, nil
	case sig == syscall.SIGTRAP:
		code, err := siginfoCode(tid)
		if err != nil {
			return ev, err
		}
		pc, err := n.pc(tid)
		if err != nil {
			return ev, err
		}
		at := pc
		if trapAdvancesPC {
			at -= uint64(len(trapInstr))
		}
		if _, ok := n.sites[at]; ok && code == trapCode {
			ev.kind, ev.addr = evBreak, at
			if at == pc {
				return ev, nil
			}
			return ev, n.setPC(tid, at)
		}
		if stepping {
			ev.kind = evStep
			return ev, nil
		}
		t.sig = sig
		ev.kind, ev.sig = evSignal, sig
		return ev, nil
	case sig == syscall.SIGSTOP:
		ev.kind = evPause
		return ev, nil
	case sig == syscall.SIGSEGV || sig == syscall.SIGBUS || sig == syscall.SIGFPE ||
		sig == syscall.SIGILL || sig == syscall.SIGABRT || sig == syscall.SIGSYS:
		t.sig = sig
		ev.kind, ev.sig = evSignal, sig
		return ev, nil
	}
	t.sig = sig
	t.stepping = stepping
	ev.kind, ev.sig = evDeliver, sig
	return ev, nil
}

func (n *nativeSession) wait(tid int) (int, unix.WaitStatus, error) {
	var ws unix.WaitStatus
	for {
		got, err := unix.Wait4(tid, &ws, unix.WALL, nil)
		if errors.Is(err, unix.EINTR) {
			continue
		}
		if err != nil {
			return 0, ws, fmt.Errorf("waiting for the program: %w", err)
		}
		return got, ws, nil
	}
}

// stepOver executes the instruction under the breakpoint thread t is
// parked on, with the others stopped.
func (n *nativeSession) stepOver(t *thread) (stopEvent, error) {
	pc, err := n.pc(t.tid)
	if err != nil {
		return stopEvent{}, err
	}
	s, ok := n.sites[pc]
	if ok {
		if err := n.poke(pc, s.orig); err != nil {
			return stopEvent{}, err
		}
	}
	ev, err := n.stepAlone(t)
	if err != nil || ev.kind == evExit {
		return ev, err
	}
	if _, still := n.sites[pc]; ok && still {
		if err := n.poke(pc, trapInstr); err != nil {
			return ev, err
		}
	}
	return ev, nil
}

// stepAlone single-steps t while the other threads stay stopped.
func (n *nativeSession) stepAlone(t *thread) (stopEvent, error) {
	for {
		if err := n.resumeThread(t, true); err != nil {
			return stopEvent{}, err
		}
		tid, ws, err := n.wait(t.tid)
		if err != nil {
			return stopEvent{}, err
		}
		ev, err := n.observe(tid, ws)
		if err != nil {
			return ev, err
		}
		switch ev.kind {
		case evClone, evDeliver:
			continue
		}
		return ev, nil
	}
}

// atSyscall reports whether thread t is about to execute a system call,
// which may block until another thread acts.
func (n *nativeSession) atSyscall(t *thread) (bool, error) {
	pc, err := n.pc(t.tid)
	if err != nil {
		return false, err
	}
	b := make([]byte, len(syscallInstr))
	if err := n.code(pc, b); err != nil {
		return false, err
	}
	return bytes.Equal(b, syscallInstr), nil
}

// run resumes the program until an event to report: thread cur runs one
// instruction when step (alone, unless it is a system call), and every
// thread runs otherwise. Every other thread is stopped when it returns.
func (n *nativeSession) run(cur int, step bool) (stopEvent, error) {
	th, ok := n.live[cur]
	if !ok {
		return stopEvent{}, fmt.Errorf("no thread %d", cur)
	}
	n.unwound = nil // every stack changes once the program runs
	clear(n.hidden)
	for _, t := range n.sortedThreads() {
		if !t.atBP {
			continue
		}
		t.atBP = false
		ev, err := n.stepOver(t)
		if err != nil {
			return ev, err
		}
		if ev.kind != evStep {
			n.cur = ev.tid
			return ev, nil
		}
		if t == th && step {
			return ev, nil
		}
	}
	others := !step
	if step {
		sys, err := n.atSyscall(th)
		if err != nil {
			return stopEvent{}, err
		}
		others = sys
	}
	if err := n.resumeThread(th, step); err != nil {
		return stopEvent{}, err
	}
	if others {
		for _, t := range n.sortedThreads() {
			if t != th && !t.running {
				if err := n.resumeThread(t, false); err != nil {
					return stopEvent{}, err
				}
			}
		}
	}
	for {
		tid, ws, err := n.wait(-1)
		if err != nil {
			return stopEvent{}, err
		}
		ev, err := n.observe(tid, ws)
		if err != nil {
			return ev, err
		}
		switch ev.kind {
		case evThreadEnd:
			continue
		case evClone, evDeliver:
			t := n.live[tid]
			if err := n.resumeThread(t, t.stepping); err != nil {
				return ev, err
			}
			continue
		case evNewborn:
			if others {
				if err := n.resumeThread(n.live[tid], false); err != nil {
					return ev, err
				}
			}
			continue
		case evPause:
			n.paused.Store(false)
		case evExit:
			return ev, nil
		}
		n.cur = ev.tid
		return ev, n.stopAll(ev.tid)
	}
}

// stopAll stops every running thread but except. A breakpoint another
// thread hits meanwhile is undone (its pc goes back to the trap, which
// it hits again when resumed); a signal stays pending.
func (n *nativeSession) stopAll(except int) error {
	for {
		var pending []*thread
		for _, t := range n.sortedThreads() {
			if t.tid == except || !t.running {
				continue
			}
			if !t.newborn && !t.stopSent {
				if err := unix.Tgkill(n.pid, t.tid, syscall.SIGSTOP); err != nil && !errors.Is(err, unix.ESRCH) {
					return fmt.Errorf("stopping thread %d: %w", t.tid, err)
				}
				t.stopSent = true
			}
			pending = append(pending, t)
		}
		if len(pending) == 0 {
			return nil
		}
		for _, t := range pending {
			if err := n.collectStop(t); err != nil {
				return err
			}
		}
	}
}

// collectStop waits until thread t stops for the SIGSTOP sent to it (or
// its initial stop) or ends.
func (n *nativeSession) collectStop(t *thread) error {
	for {
		tid, ws, err := n.wait(t.tid)
		if err != nil {
			return err
		}
		ev, err := n.observe(tid, ws)
		if err != nil {
			return err
		}
		switch ev.kind {
		case evPause, evNewborn, evThreadEnd:
			t.stopSent = false
			return nil
		case evExit:
			// The leader ended while the others were being stopped: the
			// process is gone, which the next resume reports.
			n.done = n.finish(ev.status)
			return nil
		case evSignal, evDeliver:
			// Kept in t.sig for delivery when the thread resumes.
		}
		t.stepping = false
		sig := t.sig
		t.sig = 0
		if err := n.resumeThread(t, false); err != nil {
			return err
		}
		t.sig = sig
	}
}

// finish records the end of the program once its output is forwarded.
func (n *nativeSession) finish(ws unix.WaitStatus) *exitState {
	if n.done != nil {
		return n.done
	}
	n.readers.Wait()
	e := &exitState{code: ws.ExitStatus()}
	if ws.Signaled() {
		e.code = 128 + int(ws.Signal())
		e.output = append(e.output, outputEvent{"stderr", fmt.Sprintf("the program was terminated by %s\n", unix.SignalName(ws.Signal()))})
	}
	n.done = e
	return e
}

// report turns an event into the stop the client sees.
func (n *nativeSession) report(ev stopEvent) stopState {
	switch ev.kind {
	case evExit:
		return stopState{done: n.finish(ev.status)}
	case evBreak:
		n.live[ev.tid].atBP = true
		return n.breakpointStop(ev.tid, ev.addr)
	case evSignal:
		return stopState{reason: "exception", thread: ev.tid, description: "signal " + unix.SignalName(ev.sig)}
	case evPause:
		return stopState{reason: "pause", thread: ev.tid}
	}
	return stopState{reason: "step", thread: ev.tid}
}

func (n *nativeSession) breakpointStop(tid int, addr uint64) stopState {
	s := n.sites[addr]
	reason := "function breakpoint"
	var hits []int
	var fns []string
	for id := range s.users {
		hits = append(hits, id)
		if name, ok := n.funcBps[id]; ok {
			fns = append(fns, name)
		} else {
			reason = "breakpoint"
		}
	}
	slices.Sort(hits)
	if reason == "function breakpoint" {
		// Stopped at the entry of the function, inside the inlined
		// calls starting at the same instruction.
		n.hidden[tid] = n.enteredAt(addr-n.bias, fns)
	}
	return stopState{reason: reason, thread: tid, hits: hits}
}

// enteredAt counts the inlined calls whose entry is the instruction at
// link that the stop shows as not entered yet: those inside the innermost
// call of one of the functions fns starting there, or, when none of them
// is inlined there, every call starting there.
func (n *nativeSession) enteredAt(link uint64, fns []string) int {
	chain := n.prog.inlineChain(n.prog.funcAt(link), link)
	starting := 0
	for starting < len(chain) && chain[starting].entry == link {
		starting++
	}
	for i, c := range chain[:starting] {
		if slices.Contains(fns, c.name) {
			return i
		}
	}
	return starting
}

func (n *nativeSession) pause() error {
	n.paused.Store(true)
	if err := n.proc.Signal(syscall.SIGSTOP); err != nil {
		n.paused.Store(false)
		return fmt.Errorf("pause: %w", err)
	}
	return nil
}

func (n *nativeSession) stop() {
	n.once.Do(func() {
		n.ending.Store(true)
		if err := n.proc.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			n.output("stderr", fmt.Sprintf("hidap: killing the program: %v\n", err))
		}
		n.tr.do(func() {
			for {
				var ws unix.WaitStatus
				if _, err := unix.Wait4(-1, &ws, unix.WALL, nil); err != nil {
					if errors.Is(err, unix.EINTR) {
						continue
					}
					if !errors.Is(err, unix.ECHILD) {
						n.output("stderr", fmt.Sprintf("hidap: reaping the program: %v\n", err))
					}
					return
				}
			}
		})
		n.tr.close()
		n.readers.Wait()
		if err := n.proc.Release(); err != nil {
			n.output("stderr", fmt.Sprintf("hidap: %v\n", err))
		}
		if n.cleanup != nil {
			if err := n.cleanup(); err != nil {
				n.output("stderr", fmt.Sprintf("hidap: removing the compiled program: %v\n", err))
			}
		}
	})
}

func (n *nativeSession) resume(mode stepMode, tid int) stopState {
	var st stopState
	n.tr.do(func() {
		if n.done != nil {
			st = stopState{done: n.done}
			return
		}
		n.frameRefs = nil
		hidden := n.hidden[tid]
		if _, ok := n.live[tid]; !ok {
			tid = n.cur
		}
		if _, ok := n.live[tid]; !ok {
			tid = n.memTid() // the last stop's thread has ended
		}
		var err error
		switch mode {
		case modeStart:
			st, err = n.begin(tid)
		case modeContinue:
			var ev stopEvent
			if ev, err = n.run(tid, false); err == nil {
				st = n.report(ev)
			}
		case modeNext, modeStepIn:
			st, err = n.step(tid, mode, hidden)
		case modeStepOut:
			st, err = n.stepOut(tid, hidden)
		}
		if err != nil {
			// The program is out of the debugger's control: end it. A
			// failure while stop kills the program is that kill.
			if !n.ending.Load() {
				n.output("stderr", "hidap: "+err.Error()+"\n")
			}
			if kerr := n.proc.Kill(); kerr != nil && !errors.Is(kerr, os.ErrProcessDone) {
				n.output("stderr", fmt.Sprintf("hidap: killing the program: %v\n", kerr))
			}
			n.readers.Wait()
			n.done = &exitState{code: -1}
			st = stopState{done: n.done}
		}
	})
	return st
}

// begin runs the program from its first instruction: to the entry of
// main when the launch asked to stop on entry, else until a stop.
func (n *nativeSession) begin(tid int) (stopState, error) {
	if !n.stopOnEntry {
		ev, err := n.run(tid, false)
		if err != nil {
			return stopState{}, err
		}
		return n.report(ev), nil
	}
	mains := n.prog.entriesNamed("main")
	if len(mains) == 0 {
		return stopState{reason: "entry", thread: tid}, nil
	}
	st, reached, err := n.runUntil(tid, mains[0].addr+n.bias, 0)
	if reached {
		st.reason = "entry"
		n.hidden[tid] = n.enteredAt(mains[0].addr, []string{"main"})
	}
	return st, err
}

// cfaAt is the canonical frame address of thread tid's innermost frame.
func (n *nativeSession) cfaAt(tid int) (uint64, error) {
	r, err := n.regs(tid)
	if err != nil {
		return 0, err
	}
	pc := pcOf(&r)
	rules, err := n.prog.rulesAt(pc - n.bias)
	if err != nil {
		return 0, err
	}
	regs := regSetOf(&r)
	base, ok := regs.get(rules.cfaReg)
	if !ok {
		return 0, fmt.Errorf("the frame address at %#x uses register %d", pc-n.bias, rules.cfaReg)
	}
	return uint64(int64(base) + rules.cfaOff), nil
}

// runUntil runs the program until thread tid reaches addr in the frame
// whose canonical frame address is cfa (any frame when cfa is 0). It
// reports whether it got there; otherwise the stop is another event.
func (n *nativeSession) runUntil(tid int, addr, cfa uint64) (stopState, bool, error) {
	s, err := n.insert(addr)
	if err != nil {
		return stopState{}, false, err
	}
	s.temps++
	st, reached, err := n.runToSite(tid, addr, cfa, s)
	s.temps--
	if n.done == nil {
		if rerr := n.release(addr); rerr != nil {
			return st, reached, errors.Join(err, rerr)
		}
	}
	return st, reached, err
}

func (n *nativeSession) runToSite(tid int, addr, cfa uint64, s *site) (stopState, bool, error) {
	for {
		ev, err := n.run(tid, false)
		if err != nil {
			return stopState{}, false, err
		}
		if ev.kind != evBreak || ev.addr != addr {
			return n.report(ev), false, nil
		}
		match := ev.tid == tid
		if match && cfa != 0 {
			got, err := n.cfaAt(tid)
			if err != nil {
				return stopState{}, false, err
			}
			match = got == cfa
		}
		if len(s.users) > 0 {
			return n.report(ev), match, nil
		}
		if match {
			return stopState{reason: "step", thread: tid}, true, nil
		}
		// Another thread, or a deeper activation of the same code.
		n.live[ev.tid].atBP = true
	}
}

// step runs thread tid to the start of the next source line (next), or
// of the next line or function it enters (stepIn); with modeStepOut, out
// of the inlined call it is in. Calls are run to their return through a
// breakpoint at the return address, in the frame that made them. hidden
// is the number of inlined calls the thread is shown before (enteredAt):
// stepIn enters the next of them without running.
//
// Inlined calls are frames within a physical frame: the code of a call
// inlined into the current frame is stepped over like a call, and
// leaving the current inlined call's code returns from it.
func (n *nativeSession) step(tid int, mode stepMode, hidden int) (stopState, error) {
	pc, err := n.pc(tid)
	if err != nil {
		return stopState{}, err
	}
	stepStop := stopState{reason: "step", thread: tid}
	link := pc - n.bias
	fn0 := n.prog.funcAt(link)
	if fn0 == nil || !fn0.hasLines {
		return n.stepOut(tid, 0)
	}
	if mode == modeStepIn && hidden > 0 {
		n.hidden[tid] = hidden - 1
		return stepStop, nil
	}
	cfa0, err := n.cfaAt(tid)
	if err != nil {
		return stopState{}, err
	}
	// The frames of the step: the inlined calls the thread shows itself
	// in, innermost first, and the line it shows.
	chain := n.prog.inlineChain(fn0, link)
	visible0 := chain[min(hidden, len(chain)):]
	line0 := -1
	if row, ok := n.prog.rowAt(link); ok {
		line0 = row.line
	}
	if hidden > 0 && hidden <= len(chain) {
		line0 = chain[hidden-1].callLine
	}
	if mode == modeStepOut && len(visible0) == 0 {
		return n.stepOut(tid, 0)
	}
	// stopAt reports a stop at link, before the inlined calls entered
	// there since the step began.
	stopAt := func(link uint64, entered int) (stopState, error) {
		chain := n.prog.inlineChain(n.prog.funcAt(link), link)
		k := 0
		for k < entered && k < len(chain) && chain[k].entry == link {
			k++
		}
		n.hidden[tid] = k
		return stepStop, nil
	}
	for {
		ev, err := n.run(tid, true)
		if err != nil {
			return stopState{}, err
		}
		if ev.kind != evStep {
			return n.report(ev), nil
		}
		if pc, err = n.pc(tid); err != nil {
			return stopState{}, err
		}
		if s, ok := n.sites[pc]; ok && len(s.users) > 0 {
			n.live[tid].atBP = true
			return n.breakpointStop(tid, pc), nil
		}
		link = pc - n.bias
		fn := n.prog.funcAt(link)
		cfa, err := n.cfaAt(tid)
		if err != nil {
			return stopState{}, err
		}
		chain := n.prog.inlineChain(fn, link)
		switch {
		case cfa < cfa0: // entered a callee
			if mode == modeStepIn && fn != nil && fn.hasLines {
				if n.prog.isStmtStart(link) {
					return stopAt(link, len(chain))
				}
				fn0, cfa0, visible0, line0 = fn, cfa, nil, -1
				continue
			}
			frames, err := n.unwind(tid)
			if err != nil {
				return stopState{}, err
			}
			if len(frames) < 2 {
				return stopState{}, fmt.Errorf("no caller of the code at %#x", link)
			}
			st, reached, err := n.runUntil(tid, frames[1].pc, frames[1].cfa)
			if err != nil || !reached {
				return st, err
			}
			// Back after the call, maybe at the start of the next line.
			if pc, err = n.pc(tid); err != nil {
				return stopState{}, err
			}
			link = pc - n.bias
			if mode != modeStepOut && n.prog.isStmtStart(link) && sameCalls(n.prog.inlineChain(fn0, link), visible0) {
				if row, ok := n.prog.rowAt(link); ok && row.line != line0 {
					return stopAt(link, 0)
				}
			}
		case cfa > cfa0: // returned from the function
			if fn == nil || !fn.hasLines {
				ev, err := n.run(tid, false)
				if err != nil {
					return stopState{}, err
				}
				return n.report(ev), nil
			}
			return stopAt(link, 0)
		case fn != fn0: // a tail call: the same frame runs another function
			if fn == nil || !fn.hasLines {
				return n.stepOut(tid, 0)
			}
			if mode != modeStepOut && n.prog.isStmtStart(link) {
				return stopAt(link, len(chain))
			}
			fn0, visible0, line0 = fn, nil, -1
		case !insideOf(chain, visible0): // left the current inlined call
			return stopAt(link, len(chain)-commonCalls(chain, visible0))
		case len(chain) > len(visible0): // in a call inlined into the frame
			if mode == modeStepIn && n.prog.isStmtStart(link) {
				return stopAt(link, 0)
			}
		default:
			if mode != modeStepOut && n.prog.isStmtStart(link) {
				if row, ok := n.prog.rowAt(link); ok && row.line != line0 {
					return stopAt(link, 0)
				}
			}
		}
	}
}

// insideOf reports whether the code of inlined-call chain (innermost first)
// is part of the frame whose chain is outer: outer is chain's tail.
func insideOf(chain, outer []*inlinedCall) bool {
	return len(chain) >= len(outer) && sameCalls(chain[len(chain)-len(outer):], outer)
}

func sameCalls(a, b []*inlinedCall) bool { return slices.Equal(a, b) }

// commonCalls is the number of outermost inlined calls chains a and b
// (innermost first) share.
func commonCalls(a, b []*inlinedCall) int {
	k := 0
	for k < len(a) && k < len(b) && a[len(a)-1-k] == b[len(b)-1-k] {
		k++
	}
	return k
}

// stepOut runs thread tid until it leaves the frame it shows itself in:
// the inlined call it is in (step), or its function, returning to a
// caller with source lines; without one, the program runs on.
func (n *nativeSession) stepOut(tid int, hidden int) (stopState, error) {
	pc, err := n.pc(tid)
	if err != nil {
		return stopState{}, err
	}
	link := pc - n.bias
	if fn := n.prog.funcAt(link); fn != nil && fn.hasLines && len(n.prog.inlineChain(fn, link)) > hidden {
		return n.step(tid, modeStepOut, hidden)
	}
	frames, err := n.unwind(tid)
	if err != nil {
		return stopState{}, err
	}
	if len(frames) < 2 || frames[1].fn == nil || !frames[1].fn.hasLines {
		ev, err := n.run(tid, false)
		if err != nil {
			return stopState{}, err
		}
		return n.report(ev), nil
	}
	st, _, err := n.runUntil(tid, frames[1].pc, frames[1].cfa)
	return st, err
}

// unwind is the call stack of a stopped thread, innermost first.
func (n *nativeSession) unwind(tid int) ([]frame, error) {
	if frames, ok := n.unwound[tid]; ok {
		return frames, nil
	}
	r, err := n.regs(tid)
	if err != nil {
		return nil, err
	}
	frames, err := n.prog.unwind(regSetOf(&r), n.bias, n.word)
	if err != nil {
		return nil, err
	}
	if n.unwound == nil {
		n.unwound = map[int][]frame{}
	}
	n.unwound[tid] = frames
	return frames, nil
}

func (n *nativeSession) setBreakpoints(path string, lines []int) []breakpoint {
	var out []breakpoint
	n.tr.do(func() {
		key := path
		if abs, err := filepath.Abs(path); err == nil {
			key = abs
		}
		for _, id := range n.lineBps[key] {
			n.dropBreakpoint(id)
		}
		n.lineBps[key] = nil
		for _, line := range lines {
			n.nextID++
			bp := breakpoint{ID: n.nextID, Line: line, Source: map[string]any{"path": path}}
			addrs, found := n.prog.lineAddrs(key, line)
			switch {
			case len(addrs) == 0:
				bp.Message = "no code at or after this line"
			default:
				if err := n.addBreakpoint(bp.ID, addrs); err != nil {
					bp.Message = err.Error()
					break
				}
				bp.Verified, bp.Line = true, found
				n.lineBps[key] = append(n.lineBps[key], bp.ID)
			}
			out = append(out, bp)
		}
	})
	return out
}

func (n *nativeSession) setFunctionBreakpoints(names []string) []breakpoint {
	var out []breakpoint
	n.tr.do(func() {
		for id := range n.funcBps {
			n.dropBreakpoint(id)
		}
		n.funcBps = map[int]string{}
		for _, name := range names {
			n.nextID++
			bp := breakpoint{ID: n.nextID}
			// The function's own code and every inlined call of it.
			entries := n.prog.entriesNamed(name)
			if len(entries) == 0 {
				bp.Message = "no function " + name
				out = append(out, bp)
				continue
			}
			addrs := make([]uint64, len(entries))
			for i, e := range entries {
				addrs[i] = e.addr
			}
			if err := n.addBreakpoint(bp.ID, addrs); err != nil {
				bp.Message = err.Error()
			} else {
				bp.Verified, bp.Line = true, entries[0].declLine
				if row, ok := n.prog.rowAt(entries[0].addr); ok {
					bp.Source = map[string]any{"path": row.file}
				}
				n.funcBps[bp.ID] = name
			}
			out = append(out, bp)
		}
	})
	return out
}

// addBreakpoint patches the link-time addresses of breakpoint id.
func (n *nativeSession) addBreakpoint(id int, addrs []uint64) error {
	for _, a := range addrs {
		s, err := n.insert(a + n.bias)
		if err != nil {
			return err
		}
		s.users[id] = true
		n.bpAddrs[id] = append(n.bpAddrs[id], a+n.bias)
	}
	return nil
}

// dropBreakpoint removes breakpoint id; a site an error leaves patched
// is reported.
func (n *nativeSession) dropBreakpoint(id int) {
	for _, a := range n.bpAddrs[id] {
		if s, ok := n.sites[a]; ok {
			delete(s.users, id)
			if err := n.release(a); err != nil {
				n.output("stderr", fmt.Sprintf("hidap: removing breakpoint %d: %v\n", id, err))
			}
		}
	}
	delete(n.bpAddrs, id)
}

func (n *nativeSession) stackTrace(tid int) ([]stackFrame, error) {
	var out []stackFrame
	var err error
	n.tr.do(func() {
		if n.done != nil {
			err = errors.New("the program has ended")
			return
		}
		if _, ok := n.live[tid]; !ok {
			tid = n.cur
		}
		var refs []frameRef
		if refs, err = n.frames(tid); err != nil {
			return
		}
		for _, ref := range refs {
			n.frameRefs = append(n.frameRefs, ref)
			sf := stackFrame{ID: len(n.frameRefs), Name: ref.name}
			if ref.line != 0 {
				sf.Line, sf.Column = ref.line, ref.col
				sf.Source = map[string]any{"path": ref.file, "name": filepath.Base(ref.file)}
			} else {
				sf.PresentationHint = "subtle"
			}
			out = append(out, sf)
		}
	})
	return out, err
}

// frames is the call stack of a stopped thread as the client sees it,
// innermost first: each physical frame's inlined calls, innermost first,
// then its function. A frame's position is the line-table row of its
// code, or for a frame calling an inlined call, that call's position.
// The innermost inlined calls the thread is stopped at the entry of
// (hidden) are not entered yet.
func (n *nativeSession) frames(tid int) ([]frameRef, error) {
	frames, err := n.unwind(tid)
	if err != nil {
		return nil, err
	}
	var out []frameRef
	for depth, f := range frames {
		link := f.lookupPC(n.bias)
		chain := n.prog.inlineChain(f.fn, link)
		ref := frameRef{tid: tid, f: f}
		if row, ok := n.prog.rowAt(link); ok {
			ref.file, ref.line, ref.col = row.file, row.line, row.col
		}
		if depth == 0 {
			if h := min(n.hidden[tid], len(chain)); h > 0 {
				c := chain[h-1]
				ref.file, ref.line, ref.col = c.callFile, c.callLine, c.callCol
				chain = chain[h:]
			}
		}
		for _, c := range chain {
			ref.call, ref.name = c, c.name
			out = append(out, ref)
			ref.file, ref.line, ref.col = c.callFile, c.callLine, c.callCol
		}
		ref.call, ref.name = nil, fmt.Sprintf("%#x", f.pc)
		if f.fn != nil {
			ref.name = f.fn.name
		}
		out = append(out, ref)
	}
	return out, nil
}

func (n *nativeSession) frameRef(id int) (frameRef, error) {
	if id == 0 {
		refs, err := n.frames(n.cur)
		if err != nil {
			return frameRef{}, err
		}
		if len(refs) == 0 {
			return frameRef{}, errors.New("the program is not stopped in a frame")
		}
		return refs[0], nil
	}
	if id < 1 || id > len(n.frameRefs) {
		return frameRef{}, fmt.Errorf("unknown frame %d", id)
	}
	return n.frameRefs[id-1], nil
}

func (n *nativeSession) scopes(id int) ([]scopeGroup, error) {
	var out []scopeGroup
	var err error
	n.tr.do(func() {
		var ref frameRef
		if ref, err = n.frameRef(id); err != nil {
			return
		}
		out = n.frameScopes(ref)
	})
	return out, err
}

func (n *nativeSession) frameScopes(ref frameRef) []scopeGroup {
	locals := n.locals(ref)
	groups := []scopeGroup{{name: "Locals", hint: "locals", vars: locals}}
	if n.hi == nil {
		return append(groups,
			scopeGroup{name: "Proof", hint: "virtual"}, scopeGroup{name: "EffectRow", hint: "virtual"},
			scopeGroup{name: "Grade", hint: "virtual"}, scopeGroup{name: "Region", hint: "virtual"})
	}
	var proof, effectRow, grade []variable
	d := n.decl(ref)
	if d != nil {
		proof, effectRow, grade = n.hi.proof(d), effects(d), n.hi.grade(d)
	}
	line, col := ref.line, ref.col
	return append(groups,
		scopeGroup{name: "Proof", hint: "virtual", vars: proof},
		scopeGroup{name: "EffectRow", hint: "virtual", vars: effectRow},
		scopeGroup{name: "Grade", hint: "virtual", vars: grade},
		scopeGroup{name: "Region", hint: "virtual", vars: n.hi.activeRegions(d, line, col)})
}

// decl is the source declaration of the frame's code.
func (n *nativeSession) decl(ref frameRef) *core.Decl {
	if ref.f.fn == nil || n.hi == nil {
		return nil
	}
	return n.hi.decls[ref.name]
}

// local is a runtime parameter of a frame: its machine word, or why the
// frame's registers and stack slots do not hold it.
type local struct {
	name, typ string
	prm       *param
	raw       uint64
	err       error
}

// machine is the frame's state for the location evaluator.
func (n *nativeSession) machine(ref frameRef) machineState {
	return machineState{abi: n.prog.abi, frame: &ref.f, bias: n.bias, read: n.word, fb: ref.f.fn.frameBase,
		vector: func(k int) (uint64, error) { return vector(ref.tid, k) }}
}

// frameLocals are the frame's parameters with their words read from the
// registers and stack slots their location lists name.
func (n *nativeSession) frameLocals(ref frameRef) []local {
	fn := ref.f.fn
	if fn == nil {
		return nil
	}
	params := fn.params
	if ref.call != nil {
		params = ref.call.params
	}
	d := n.decl(ref)
	m := n.machine(ref)
	out := make([]local, len(params))
	for i := range params {
		prm := &params[i]
		out[i] = local{name: prm.name, typ: paramType(d, prm.name), prm: prm}
		out[i].raw, out[i].err = n.prog.paramValue(prm, m)
	}
	return out
}

// locals are the frame's parameters, then the declaration's erased
// parameters.
func (n *nativeSession) locals(ref frameRef) []variable {
	ls := n.frameLocals(ref)
	vars := make([]variable, 0, len(ls))
	for _, l := range ls {
		v := variable{Name: l.name, Type: l.typ}
		switch {
		case errors.Is(l.err, errOptimizedOut):
			v.Value = "<optimized out>"
		case errors.Is(l.err, errUnavailable):
			v.Value = "<unavailable>"
		case l.err != nil:
			v.Value = "<" + l.err.Error() + ">"
		default:
			v.Value = n.format(l.raw, l.typ)
		}
		vars = append(vars, v)
	}
	if d := n.decl(ref); d != nil {
		vars = append(vars, n.hi.ghosts(d)...)
	}
	return vars
}

// format shows a machine word as a value of a HILANG type: numbers in
// decimal, other words (references to shared cells, arrays, data) as
// addresses.
func (n *nativeSession) format(v uint64, typ string) string {
	if baseType(typ) == "String" {
		s, truncated, err := n.readString(v, displayedString)
		if err != nil {
			return fmt.Sprintf("<string at %#x: %v>", v, err)
		}
		if truncated > 0 {
			return strconv.Quote(s) + fmt.Sprintf("… (%d bytes)", truncated)
		}
		return strconv.Quote(s)
	}
	dv, err := wordValue(v, typ, nil)
	if err != nil {
		return fmt.Sprintf("%#x", v)
	}
	return dv.String()
}

// The bytes of a string shown as a variable's value, and read for an
// expression.
const (
	displayedString = 256
	evaluatedString = 1 << 16
)

// readString reads at most limit bytes of the HILANG string at p (its
// bytes at p, its length in the word before), and its length when it is
// longer.
func (n *nativeSession) readString(p uint64, limit uint64) (string, uint64, error) {
	length, err := n.word(p - 8)
	if err != nil {
		return "", 0, err
	}
	if length > 1<<40 {
		return "", 0, fmt.Errorf("length %d", length)
	}
	k := min(length, limit)
	b := make([]byte, k)
	if k > 0 {
		if err := n.peek(p, b); err != nil {
			return "", 0, err
		}
	}
	if length > limit {
		return string(b), length, nil
	}
	return string(b), 0, nil
}

// baseType is the type a refinement type refines: "{v : Int | v ≥ 1}"
// is an Int.
func baseType(typ string) string {
	if strings.HasPrefix(typ, "{") {
		if _, rest, ok := strings.Cut(typ, ":"); ok {
			typ, _, _ = strings.Cut(rest, "|")
		}
	}
	typ = strings.TrimSpace(typ)
	head, _, _ := strings.Cut(typ, " ")
	return head
}

// scope resolves the variables of the frame; it runs on the tracer.
func (n *nativeSession) scope(ref frameRef) scopeOf {
	ls := n.frameLocals(ref)
	str := func(p uint64) (string, error) {
		s, truncated, err := n.readString(p, evaluatedString)
		if err == nil && truncated > 0 {
			err = fmt.Errorf("a string of %d bytes is longer than the debugger evaluates", truncated)
		}
		return s, err
	}
	return func(name string) (dval, bool, error) {
		for _, l := range ls {
			if l.name == name {
				if l.err != nil {
					return dval{}, true, l.err
				}
				v, err := wordValue(l.raw, l.typ, str)
				return v, true, err
			}
		}
		if d := n.decl(ref); d != nil {
			for _, g := range n.hi.ghosts(d) {
				if g.Name == name {
					return dval{}, true, errors.New("erased: it has no run-time value")
				}
			}
		}
		return dval{}, false, nil
	}
}

func (n *nativeSession) evalIn(id int, f func(scopeOf) error) error {
	var err error
	n.tr.do(func() {
		var ref frameRef
		if ref, err = n.frameRef(id); err != nil {
			return
		}
		err = f(n.scope(ref))
	})
	return err
}

// setVariable stores the value of an expression in a parameter of a
// frame: in its stack slot, or in its register, which is the thread's
// register while the frames inside have not saved it, else the slot a
// callee saved it in.
func (n *nativeSession) setVariable(id int, name, value string) (variable, error) {
	var out variable
	var err error
	n.tr.do(func() {
		var ref frameRef
		if ref, err = n.frameRef(id); err != nil {
			return
		}
		var l *local
		for _, c := range n.frameLocals(ref) {
			if c.name == name {
				l = &c
				break
			}
		}
		if l == nil {
			err = fmt.Errorf("%s is not a runtime parameter of %s", name, ref.name)
			return
		}
		var v dval
		if v, err = evalString(value, n.scope(ref)); err != nil {
			return
		}
		var w uint64
		if w, err = v.word(l.typ); err != nil {
			return
		}
		var pl place
		if pl, err = n.prog.paramPlace(l.prm, n.machine(ref)); err != nil {
			err = fmt.Errorf("%s: %w", name, err)
			return
		}
		if err = n.store(ref, pl, w); err != nil {
			err = fmt.Errorf("%s: %w", name, err)
			return
		}
		if err = n.refresh(ref.tid); err != nil {
			return
		}
		out = variable{Name: name, Type: l.typ, Value: n.format(w, l.typ)}
	})
	return out, err
}

// store writes w to the place pl of frame ref.
func (n *nativeSession) store(ref frameRef, pl place, w uint64) error {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], w)
	switch pl.kind {
	case inMemory:
		return n.poke(pl.addr, b[:])
	case inVector:
		return setVector(ref.tid, int(pl.reg-n.prog.abi.vectorLo), w)
	case computed:
		return errors.New("its value is computed here: it has no storage to assign")
	}
	switch slot := ref.f.regs.slot[pl.reg]; slot {
	case slotNone:
		return errors.New("its register is not recoverable in this frame")
	case slotLive:
		r, err := n.regs(ref.tid)
		if err != nil {
			return err
		}
		*regField(&r, pl.reg) = w
		if err := unix.PtraceSetRegs(ref.tid, &r); err != nil {
			return fmt.Errorf("setting the registers of thread %d: %w", ref.tid, err)
		}
		return nil
	default:
		return n.poke(slot, b[:])
	}
}

// refresh unwinds thread tid again after a store, keeping the frame ids
// the client holds.
func (n *nativeSession) refresh(tid int) error {
	delete(n.unwound, tid)
	frames, err := n.unwind(tid)
	if err != nil {
		return err
	}
	for i := range n.frameRefs {
		if r := &n.frameRefs[i]; r.tid == tid && r.f.depth < len(frames) {
			r.f = frames[r.f.depth]
		}
	}
	return nil
}
