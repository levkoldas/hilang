package dap

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/backend"
	"hilang/internal/compiler"
	"hilang/internal/hash"
	"hilang/internal/syntax"
)

// interpFuel bounds the interpreter steps of one debugged run.
const interpFuel = 200_000_000

// errDetached aborts the interpreter of a session that ended.
var errDetached = errors.New("debug session ended")

// callFrame is one active function call of the interpreted program.
type callFrame struct {
	fn    string
	decl  *syntax.Decl // the source function it runs, nil for runtime code
	depth int
	args  []uint64
}

// outcome is how an interpreted run ended.
type outcome struct {
	res   backend.Interpretation
	err   error
	diags []string
}

// interpSession runs a program the host cannot execute natively under
// the backend's reference interpreter (compiler.Interpret) on its own
// goroutine. Every call of a source function is a stop point, where the
// session parks the interpreter while the program is paused: breakpoints
// bind to the entry of the source function containing their line, and
// stepping moves between source function calls.
type interpSession struct {
	path        string
	src         []byte
	decls       map[string]*syntax.Decl
	opt         compiler.Options
	args        []uint64
	stopOnEntry bool

	resumeCh chan stepMode
	stopCh   chan stopState
	detach   chan struct{}
	once     sync.Once

	mu        sync.Mutex
	lineBps   map[string]int // source function → breakpoint id
	funcBps   map[string]int
	nextID    int
	stack     []callFrame
	mode      stepMode
	modeDepth int
	started   bool
	finished  *exitState
	// live are the argument words of the call the interpreter is parked
	// at: the callee reads them when it resumes.
	live []uint64
}

func newInterpSession(program string, src []byte, target string, modulePath []string, args []string, stopOnEntry bool) (*interpSession, error) {
	f, err := syntax.Parse(src, hash.Bytes(src))
	if err != nil {
		var se *syntax.Error
		if errors.As(err, &se) {
			line, col := compiler.LineCol(src, int(se.Span.Lo))
			return nil, fmt.Errorf("launch: %s:%d:%d: %s", program, line, col, se.Message)
		}
		return nil, fmt.Errorf("launch: %w", err)
	}
	values := make([]uint64, len(args))
	for i, a := range args {
		v, err := strconv.ParseInt(a, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("launch: argument %q: the interpreter takes integer arguments", a)
		}
		values[i] = uint64(v)
	}
	r := &interpSession{
		path: program, src: src, decls: map[string]*syntax.Decl{},
		opt: compiler.Options{
			Target: target, Emit: "elf", ModulePath: modulePath, SourcePath: program,
		},
		args:        values,
		stopOnEntry: stopOnEntry,
		resumeCh:    make(chan stepMode),
		stopCh:      make(chan stopState, 1),
		detach:      make(chan struct{}),
		lineBps:     map[string]int{},
		funcBps:     map[string]int{},
	}
	for i := range f.Decls {
		if d := &f.Decls[i]; d.Body != nil && d.Name != "" {
			r.decls[d.Name] = d
		}
	}
	return r, nil
}

func (r *interpSession) stop() { r.once.Do(func() { close(r.detach) }) }

func (r *interpSession) pause() error {
	return errors.New("the reference interpreter stops only at source function calls; it cannot pause")
}

func (r *interpSession) threads() []threadInfo { return []threadInfo{{ID: 1, Name: "main"}} }

// declOf is the source function a backend function runs: workers are
// named after their declaration ("f$body", "h$op$0").
func (r *interpSession) declOf(fn string) *syntax.Decl {
	name, _, isWorker := strings.Cut(fn, "$")
	if !isWorker {
		return nil
	}
	return r.decls[name]
}

func (r *interpSession) lineOf(offset uint32) (int, int) { return compiler.LineCol(r.src, int(offset)) }

func (r *interpSession) id() int {
	r.nextID++
	return r.nextID
}

// setBreakpoints binds each line to the entry of the innermost source
// function whose declaration spans it.
func (r *interpSession) setBreakpoints(path string, lines []int) []breakpoint {
	same := samePath(path, r.path)
	r.mu.Lock()
	defer r.mu.Unlock()
	r.lineBps = map[string]int{}
	out := make([]breakpoint, 0, len(lines))
	for _, line := range lines {
		bp := breakpoint{ID: r.id(), Line: line}
		if !same {
			bp.Message = "not the launched program"
			out = append(out, bp)
			continue
		}
		var best *syntax.Decl
		for _, d := range r.decls {
			first, _ := r.lineOf(d.Span.Lo)
			last, _ := r.lineOf(d.Span.Hi)
			if line >= first && line <= last && (best == nil || d.Span.Lo > best.Span.Lo) {
				best = d
			}
		}
		if best == nil {
			bp.Message = "no function at this line"
		} else {
			r.lineBps[best.Name] = bp.ID
			bp.Verified = true
			bp.Line, _ = r.lineOf(best.Span.Lo)
			bp.Message = "bound to the entry of " + best.Name + " (the interpreter stops at function calls)"
		}
		out = append(out, bp)
	}
	return out
}

func (r *interpSession) setFunctionBreakpoints(names []string) []breakpoint {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.funcBps = map[string]int{}
	out := make([]breakpoint, 0, len(names))
	for _, name := range names {
		bp := breakpoint{ID: r.id()}
		if d, ok := r.decls[name]; ok {
			r.funcBps[name] = bp.ID
			bp.Verified = true
			bp.Line, _ = r.lineOf(d.Span.Lo)
		} else {
			bp.Message = "no function " + name
		}
		out = append(out, bp)
	}
	return out
}

func samePath(a, b string) bool {
	x, errA := filepath.Abs(a)
	y, errB := filepath.Abs(b)
	return errA == nil && errB == nil && x == y
}

// resume runs the program in mode until it stops or ends.
func (r *interpSession) resume(mode stepMode, _ int) stopState {
	r.mu.Lock()
	if r.finished != nil {
		done := r.finished
		r.mu.Unlock()
		return stopState{done: done}
	}
	if !r.started {
		r.started, r.mode, r.modeDepth = true, mode, 0
		r.mu.Unlock()
		go r.exec()
	} else {
		r.mu.Unlock()
		select {
		case r.resumeCh <- mode:
		case <-r.detach:
			return stopState{done: &exitState{code: -1}}
		}
	}
	st := <-r.stopCh
	if st.done != nil {
		r.mu.Lock()
		r.finished = st.done
		r.stack = nil
		r.mu.Unlock()
	}
	return st
}

func (r *interpSession) exec() {
	res, rep, err := compiler.Interpret(r.src, r.opt, r.args, interpFuel, r.onCall)
	o := outcome{res: res, err: err, diags: rep.Diagnostics}
	r.stopCh <- stopState{done: o.exit()}
}

// exit is how the run ended: the diagnostics of a failed run, the
// program's output, and the status the native program exits with (the
// low byte of the entry's result).
func (o *outcome) exit() *exitState {
	e := &exitState{code: -1}
	if o.err != nil || o.res.Trapped {
		text := "the program trapped\n"
		if o.err != nil {
			text = o.describe()
		}
		e.output = append(e.output, outputEvent{"stderr", text})
	}
	if len(o.res.Stdout) > 0 {
		e.output = append(e.output, outputEvent{"stdout", string(o.res.Stdout)})
	}
	if o.err == nil && !o.res.Trapped {
		e.code = int(o.res.Exit & 0xff)
	}
	return e
}

// onCall runs on the interpreter goroutine before every call: it tracks
// the call stack and parks the interpreter at stops.
func (r *interpSession) onCall(fn string, depth int, args []uint64) error {
	decl := r.declOf(fn)
	r.mu.Lock()
	r.stack = append(r.stack[:min(depth, len(r.stack))], callFrame{fn: fn, decl: decl, depth: depth, args: slices.Clone(args)})
	var st stopState
	if decl != nil {
		st = r.stopReason(decl, depth)
	}
	r.mu.Unlock()
	if st.reason == "" {
		return nil
	}
	st.thread = 1
	r.mu.Lock()
	r.live = args
	r.mu.Unlock()
	r.stopCh <- st
	select {
	case mode := <-r.resumeCh:
		r.mu.Lock()
		r.mode, r.modeDepth, r.live = mode, depth, nil
		r.mu.Unlock()
		return nil
	case <-r.detach:
		return errDetached
	}
}

func (r *interpSession) stopReason(decl *syntax.Decl, depth int) stopState {
	switch {
	case r.mode == modeStart && r.stopOnEntry:
		return stopState{reason: "entry"}
	case r.mode == modeStepIn,
		r.mode == modeNext && depth <= r.modeDepth,
		r.mode == modeStepOut && depth < r.modeDepth:
		return stopState{reason: "step"}
	}
	if id, ok := r.funcBps[decl.Name]; ok {
		return stopState{reason: "function breakpoint", hits: []int{id}}
	}
	if id, ok := r.lineBps[decl.Name]; ok {
		return stopState{reason: "breakpoint", hits: []int{id}}
	}
	return stopState{}
}

// sourceFrames are the stopped program's source function calls,
// innermost first, with their frame ids (stack index + 1).
func (r *interpSession) sourceFrames() ([]callFrame, []int) {
	var frames []callFrame
	var ids []int
	for i := len(r.stack) - 1; i >= 0; i-- {
		if r.stack[i].decl != nil {
			frames = append(frames, r.stack[i])
			ids = append(ids, i+1)
		}
	}
	return frames, ids
}

func (r *interpSession) stackTrace(int) ([]stackFrame, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	frames, ids := r.sourceFrames()
	out := make([]stackFrame, len(frames))
	for i, f := range frames {
		line, col := r.lineOf(f.decl.Span.Lo)
		out[i] = stackFrame{ID: ids[i], Name: f.decl.Name, Line: line, Column: col,
			Source: map[string]any{"path": r.path, "name": filepath.Base(r.path)}}
	}
	return out, nil
}

func (r *interpSession) frame(id int) (callFrame, error) {
	if id < 1 || id > len(r.stack) || r.stack[id-1].decl == nil {
		return callFrame{}, fmt.Errorf("unknown frame %d", id)
	}
	return r.stack[id-1], nil
}

// runtimeParams are the indexes into a frame's argument words of its
// runtime parameters (explicit binders with nonzero multiplicity, in
// order), by binder.
func runtimeParams(f callFrame) []int {
	idx := make([]int, len(f.decl.Binders))
	i := 0
	for k, b := range f.decl.Binders {
		idx[k] = -1
		if b.Kind != syntax.BinderExplicit || b.Mult == 0 || i >= len(f.args) {
			continue
		}
		idx[k] = i
		i++
	}
	return idx
}

func binderType(b syntax.Binder) string {
	if b.Type == nil {
		return ""
	}
	return b.Type.Name
}

// locals are a frame's runtime parameters with their argument words as
// values of their types.
func locals(f callFrame) []variable {
	var vars []variable
	for k, i := range runtimeParams(f) {
		if i < 0 {
			continue
		}
		b := f.decl.Binders[k]
		typ := binderType(b)
		value := fmt.Sprintf("%#x", f.args[i])
		if v, err := wordValue(f.args[i], typ, nil); err == nil {
			value = v.String()
		}
		vars = append(vars, variable{Name: b.Name, Value: value, Type: typ})
	}
	return vars
}

// scope resolves a frame's variables: its runtime parameters; an erased
// one has no value.
func scopeOfFrame(f callFrame) scopeOf {
	idx := runtimeParams(f)
	return func(name string) (dval, bool, error) {
		for k, b := range f.decl.Binders {
			if b.Name != name {
				continue
			}
			if idx[k] < 0 {
				return dval{}, true, errors.New("erased: it has no run-time value")
			}
			v, err := wordValue(f.args[idx[k]], binderType(b), nil)
			return v, true, err
		}
		return dval{}, false, nil
	}
}

func (r *interpSession) scopes(id int) ([]scopeGroup, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	f, err := r.frame(id)
	if err != nil {
		return nil, err
	}
	d := f.decl
	proof := make([]variable, 0, len(d.Contracts))
	for i, c := range d.Contracts {
		text := c.Text
		if c.Pred != nil {
			text = c.Pred.String()
		}
		proof = append(proof, variable{Name: fmt.Sprintf("%s#%d", c.Kind, i), Value: text, Type: "Contract"})
	}
	var effects []variable
	if d.Effect != nil {
		for _, it := range d.Effect.Items {
			effects = append(effects, variable{Name: it.Name, Value: "declared", Type: "Effect"})
		}
		if d.Effect.Tail != "" {
			effects = append(effects, variable{Name: d.Effect.Tail, Value: "row tail", Type: "EffectRow"})
		}
	}
	var grade []variable
	if d.Grade != nil {
		grade = append(grade, variable{Name: "grade", Value: gradeText(d.Grade), Type: "Grade"})
	}
	return []scopeGroup{
		{name: "Locals", hint: "locals", vars: locals(f)},
		{name: "Proof", hint: "virtual", vars: proof},
		{name: "EffectRow", hint: "virtual", vars: effects},
		{name: "Grade", hint: "virtual", vars: grade},
		// Every frame stands at its function's declaration, outside any
		// lexical region.
		{name: "Region", hint: "virtual"},
	}, nil
}

func gradeText(g *syntax.GradeExpr) string {
	switch g.Kind {
	case syntax.GradeInt:
		return strconv.FormatInt(int64(g.Value), 10)
	case syntax.GradeVar, syntax.GradeInf:
		return g.Name
	}
	args := make([]string, len(g.Args))
	for i := range g.Args {
		args[i] = gradeText(&g.Args[i])
	}
	return g.Name + "(" + strings.Join(args, ",") + ")"
}

// frameID is the frame id 0 names: the innermost source function call.
func (r *interpSession) frameID(id int) (int, error) {
	if id != 0 {
		return id, nil
	}
	_, ids := r.sourceFrames()
	if len(ids) == 0 {
		return 0, errors.New("the program is not stopped in a function")
	}
	return ids[0], nil
}

func (r *interpSession) evalIn(id int, f func(scopeOf) error) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	id, err := r.frameID(id)
	if err != nil {
		return err
	}
	fr, err := r.frame(id)
	if err != nil {
		return err
	}
	return f(scopeOfFrame(fr))
}

// setVariable assigns a runtime parameter of the call the interpreter is
// parked at, before its body runs; the outer calls have read theirs.
func (r *interpSession) setVariable(id int, name, value string) (variable, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	id, err := r.frameID(id)
	if err != nil {
		return variable{}, err
	}
	fr, err := r.frame(id)
	if err != nil {
		return variable{}, err
	}
	if id != len(r.stack) || r.live == nil {
		return variable{}, fmt.Errorf("%s has started: only the parameters of the call the program is stopped at can be set", fr.decl.Name)
	}
	idx := runtimeParams(fr)
	for k, b := range fr.decl.Binders {
		if b.Name != name || idx[k] < 0 {
			continue
		}
		v, err := evalString(value, scopeOfFrame(fr))
		if err != nil {
			return variable{}, err
		}
		typ := binderType(b)
		w, err := v.word(typ)
		if err != nil {
			return variable{}, err
		}
		r.live[idx[k]], fr.args[idx[k]] = w, w
		shown, _ := wordValue(w, typ, nil)
		return variable{Name: name, Value: shown.String(), Type: typ}, nil
	}
	return variable{}, fmt.Errorf("%s is not a runtime parameter of %s", name, fr.decl.Name)
}

// describe formats a failed run's located diagnostics.
func (o *outcome) describe() string {
	return describeDiagnostics(o.diags, o.err)
}

// describeDiagnostics formats the error diagnostics of a failed
// compilation or run, or err when none is located.
func describeDiagnostics(diags []string, err error) string {
	var b strings.Builder
	for _, line := range diags {
		var d struct {
			Severity string `json:"severity"`
			Code     string `json:"code"`
			Message  string `json:"message"`
			Span     struct {
				File string `json:"file"`
				Line int    `json:"line"`
				Col  int    `json:"col"`
			} `json:"span"`
		}
		if json.Unmarshal([]byte(line), &d) != nil || d.Severity != "error" {
			continue
		}
		if d.Span.File != "" {
			fmt.Fprintf(&b, "%s:%d:%d: ", d.Span.File, d.Span.Line, d.Span.Col)
		}
		fmt.Fprintf(&b, "%s: %s\n", d.Code, d.Message)
	}
	if b.Len() == 0 {
		b.WriteString(err.Error() + "\n")
	}
	return b.String()
}
