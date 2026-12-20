package backend

import (
	"errors"
	"fmt"
)

// The reference interpreter runs a program's threads one at a time on a
// deterministic schedule. A spawned task starts at once, its spawner
// first in line after it; a thread gives way to the next ready one, round
// robin, after each atomic operation, and waits at a join until the
// joined task finished. A program whose threads make progress only
// together (a barrier spinning on an atomic counter) therefore runs, and
// the schedule, fixed by the sequence of each thread's atomics, is the
// same for every optimization of a race-free program. Each thread has
// the activation storage and the arena of its own, as each native thread
// has its stack and its arena record. An exit, a trap or running out of
// fuel in any thread ends the run, as exit_group ends the process.
//
// A thread is a goroutine, and only the one holding the run executes:
// handing it over is a channel send, which orders every access of the
// interpreter's state.

// Each spawned thread's arena: thread k's starts at
// interpreterThreadArenaBase + k·interpreterThreadArenaBytes, above the
// frames, below 2^47 like a user-space mapping.
const (
	interpreterThreadArenaBase  = 1 << 43
	interpreterThreadArenaBytes = 1 << 32
	interpreterMaxThreads       = (1<<47 - interpreterThreadArenaBase) / interpreterThreadArenaBytes
)

// errAborted unwinds a parked thread once its run has ended.
var errAborted = errors.New("the run ended")

// ithread is one thread of a run: its activation storage and arena
// pointer while another thread runs, the channel that resumes it, and,
// for a spawned task, its result and the threads joining it.
type ithread struct {
	frames  []*iframe
	heap    uint64
	wake    chan struct{}
	done    bool
	result  uint64
	joiners []*ithread
}

// ischeduler is the schedule of a run with threads: the thread running,
// those ready in order, each task's thread by its task block, and the
// failure a spawned thread ended the run with, which the main thread
// returns.
type ischeduler struct {
	main, cur *ithread
	ready     []*ithread
	tasks     map[uint64]*ithread
	abort     chan struct{}
	failure   error
}

// scheduler is the run's schedule, created at its first spawn with the
// running thread as its main thread.
func (in *irInterpreter) scheduler() *ischeduler {
	if in.sched == nil {
		main := &ithread{wake: make(chan struct{}, 1)}
		in.sched = &ischeduler{main: main, cur: main, tasks: map[uint64]*ithread{}, abort: make(chan struct{})}
	}
	return in.sched
}

// stopThreads ends the run's schedule: the threads still parked unwind
// and exit.
func (in *irInterpreter) stopThreads() {
	if in.sched != nil {
		close(in.sched.abort)
		in.sched = nil
	}
}

// resume makes next the running thread, with its storage and arena, and
// wakes it.
func (in *irInterpreter) resume(s *ischeduler, next *ithread) {
	s.cur = next
	in.frames, in.heap = next.frames, next.heap
	next.wake <- struct{}{}
}

// switchTo runs next and parks the running thread until it is resumed.
// The main thread, resumed because a spawned thread failed, returns the
// failure.
func (in *irInterpreter) switchTo(s *ischeduler, next *ithread) error {
	cur := s.cur
	cur.frames, cur.heap = in.frames, in.heap
	in.resume(s, next)
	select {
	case <-cur.wake:
	case <-s.abort:
		return errAborted
	}
	if cur == s.main && s.failure != nil {
		return s.failure
	}
	return nil
}

// yield gives way to the next ready thread, if any.
func (in *irInterpreter) yield() error {
	s := in.sched
	if s == nil || len(s.ready) == 0 {
		return nil
	}
	next := s.ready[0]
	s.ready = append(s.ready[1:], s.cur)
	return in.switchTo(s, next)
}

// spawn starts fn on the closure and argument of the task block at task
// and runs it until it gives way. Its calls count their depth from
// depth, the spawn's call depth plus one, as onCall reports them.
func (in *irInterpreter) spawn(fn *Function, task uint64, depth int) error {
	s := in.scheduler()
	if in.spawned >= interpreterMaxThreads {
		return fmt.Errorf("more than %d spawned tasks", interpreterMaxThreads)
	}
	t := &ithread{wake: make(chan struct{}, 1), heap: interpreterThreadArenaBase + uint64(in.spawned)*interpreterThreadArenaBytes}
	in.spawned++
	s.tasks[task] = t
	args := []uint64{in.load(task + 16), in.load(task + 24)}
	go in.runThread(s, t, fn, task, args, depth)
	s.ready = append([]*ithread{s.cur}, s.ready...)
	return in.switchTo(s, t)
}

// runThread is the goroutine of thread t: once resumed it runs fn on
// args, stores the result in the task block and hands the run to the
// next ready thread, or ends the run on a failure by resuming the main
// thread with it.
func (in *irInterpreter) runThread(s *ischeduler, t *ithread, fn *Function, task uint64, args []uint64, depth int) {
	select {
	case <-t.wake:
	case <-s.abort:
		return
	}
	r, err := in.call(fn, args, depth)
	switch {
	case errors.Is(err, errAborted):
		return
	case err != nil:
		s.failure = err
		in.resume(s, s.main)
		return
	}
	in.store(task+8, r)
	t.done, t.result = true, r
	s.ready = append(s.ready, t.joiners...)
	t.joiners = nil
	if len(s.ready) == 0 {
		s.failure = fmt.Errorf("deadlock: every thread waits at a join")
		in.resume(s, s.main)
		return
	}
	next := s.ready[0]
	s.ready = s.ready[1:]
	in.resume(s, next)
}

// join waits until the task at task finished and is its result.
func (in *irInterpreter) join(task uint64) (uint64, error) {
	s := in.sched
	var t *ithread
	if s != nil {
		t = s.tasks[task]
	}
	if t == nil {
		return 0, fmt.Errorf("join of a task never spawned")
	}
	for !t.done {
		if len(s.ready) == 0 {
			return 0, fmt.Errorf("deadlock: every thread waits at a join")
		}
		t.joiners = append(t.joiners, s.cur)
		next := s.ready[0]
		s.ready = s.ready[1:]
		if err := in.switchTo(s, next); err != nil {
			return 0, err
		}
	}
	return t.result, nil
}
