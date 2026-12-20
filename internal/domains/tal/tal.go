// Package tal implements the machine-level assurance passes of §16.11 on
// the machine code the backend emits for the module. tal-check is a typed
// assembly language checker in the style of Morrisett, Walker, Crary & Glew
// (TOPLAS 1999) and its stack-based extension (STAL, Morrisett et al.,
// JFP 2002), run on the decoded x86-64 instructions independently of the
// optimizer: each function gets a typed interface — the stack type
// (frame depth) at every label, the callee-saved registers it saves — and
// the checker verifies that every control transfer has a static target
// with a consistent stack type, that every stack access stays inside the
// frame (or the System V red zone), that the frame is empty and every
// callee-saved register holds its caller's value at each return and tail
// call, and that the program leaves only through returns or the exit
// system call. pcc-emit packages the checked interfaces and the module's
// certificate chain into an ELF note (proof-carrying code) and validates
// it by reading the object back and re-checking the code against it.
package tal

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// DiagCode is the diagnostic code of the machine-level passes.
const DiagCode = "domain-tal"

// Line is one line of a function's code: a label or an instruction.
type Line struct {
	Label string
	Inst  string
}

// Func is one function of the machine code.
type Func struct {
	Name  string
	Entry bool // the program entry (startup code, exits by system call)
	Lines []Line
}

// Code is the module's machine code for x86-64.
type Code struct {
	Funcs []Func
	Text  []byte // the encoded instructions
	// Globals are the registers the whole program reserves (the arena's
	// pointer and limit when it allocates): every function may update
	// them, none saves them.
	Globals []string
	// Refused is the number of optimization changes the backend refused
	// compiling the module (backend.Report.ChangesRefused).
	Refused int
}

// Compile emits the module for x86-64 (baseline CPU, the given
// optimization level) and decodes every function.
func Compile(md *core.ModuleData, opt int) (Code, error) {
	features, err := backend.ParseCPU(backend.X86_64, "x86-64", nil)
	if err != nil {
		return Code{}, err
	}
	store, err := query.NewStore("")
	if err != nil {
		return Code{}, err
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	obj, rep, err := backend.Emit(*md, hash.Bytes(core.Encode(*md)), backend.Options{Target: backend.X86_64, CPU: features, Opt: opt}, engine)
	if err != nil {
		return Code{}, err
	}
	text, err := backend.Listing(backend.X86_64, obj.Text, obj.Funcs, obj.Relocs)
	if err != nil {
		return Code{}, err
	}
	entries := map[string]bool{}
	code := Code{Text: obj.Text, Refused: rep.ChangesRefused}
	for _, f := range obj.Funcs {
		entries[f.Name] = f.Entry
		if f.Heap && code.Globals == nil {
			code.Globals = []string{"r14", "r15"}
		}
	}
	for line := range strings.Lines(text) {
		line = strings.TrimRight(line, "\n")
		switch {
		case line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "\t."):
		case strings.HasPrefix(line, "\t"):
			if len(code.Funcs) > 0 {
				f := &code.Funcs[len(code.Funcs)-1]
				f.Lines = append(f.Lines, Line{Inst: strings.TrimSpace(line)})
			}
		case strings.HasSuffix(line, ":") && strings.HasPrefix(line, "."):
			if len(code.Funcs) > 0 {
				f := &code.Funcs[len(code.Funcs)-1]
				f.Lines = append(f.Lines, Line{Label: strings.TrimSuffix(line, ":")})
			}
		case strings.HasSuffix(line, ":"):
			name := strings.TrimSuffix(line, ":")
			code.Funcs = append(code.Funcs, Func{Name: name, Entry: entries[name]})
		}
	}
	return code, nil
}

// Interface is a function's typed machine interface.
type Interface struct {
	Name string `json:"name"`
	// Frame is the deepest stack the function uses, in bytes below its
	// entry stack pointer.
	Frame int `json:"frame"`
	// Saves are the callee-saved registers it saves and restores.
	Saves []string `json:"saves"`
	// Labels is the stack type (frame depth) at each label.
	Labels map[string]int `json:"labels"`
	// Calls are the functions it calls directly.
	Calls []string `json:"calls"`
}

var calleeSaved = []string{"rbx", "rbp", "r12", "r13", "r14", "r15"}

// reg64 maps a register name to its 64-bit register, or "".
func reg64(r string) string {
	r = strings.TrimSpace(r)
	switch r {
	case "rax", "eax", "ax", "al", "ah":
		return "rax"
	case "rbx", "ebx", "bx", "bl", "bh":
		return "rbx"
	case "rcx", "ecx", "cx", "cl", "ch":
		return "rcx"
	case "rdx", "edx", "dx", "dl", "dh":
		return "rdx"
	case "rsi", "esi", "si", "sil":
		return "rsi"
	case "rdi", "edi", "di", "dil":
		return "rdi"
	case "rbp", "ebp", "bp", "bpl":
		return "rbp"
	case "rsp", "esp", "sp", "spl":
		return "rsp"
	}
	if strings.HasPrefix(r, "r") {
		n := strings.TrimRight(r[1:], "dwb")
		if k, err := strconv.Atoi(n); err == nil && k >= 8 && k <= 15 {
			return "r" + n
		}
	}
	return ""
}

// noWrite are the mnemonics that do not write their first operand.
var noWrite = map[string]bool{"cmp": true, "test": true, "push": true, "jmp": true, "call": true, "ret": true,
	"syscall": true, "nop": true, "ud2": true, "ucomisd": true, "comisd": true, "prefetcht0": true, "prefetcht1": true,
	"prefetcht2": true, "prefetchnta": true, "lfence": true, "mfence": true, "sfence": true, "endbr64": true, "bt": true,
	"pause": true, "hlt": true, "cli": true, "sti": true, "int3": true, "lidt": true, "iretq": true}

type state struct {
	depth int
	// regs is what each callee-saved register holds: its caller's value
	// ("=r"), or a clobbered value ("").
	regs map[string]string
	// slots is what each saved stack slot holds, by depth.
	slots map[int]string
}

func (s state) clone() state {
	c := state{depth: s.depth, regs: map[string]string{}, slots: map[int]string{}}
	for k, v := range s.regs {
		c.regs[k] = v
	}
	for k, v := range s.slots {
		c.slots[k] = v
	}
	return c
}

// Check checks every function of the code and returns their interfaces.
func Check(code Code) ([]Interface, error) {
	names := map[string]bool{}
	for _, f := range code.Funcs {
		names[f.Name] = true
	}
	var out []Interface
	saved := slices.DeleteFunc(slices.Clone(calleeSaved), func(r string) bool { return slices.Contains(code.Globals, r) })
	for _, f := range code.Funcs {
		itf, err := checkFunc(f, names, saved)
		if err != nil {
			return nil, err
		}
		out = append(out, itf)
	}
	return out, nil
}

func operands(inst string) (string, []string) {
	mn, rest, _ := strings.Cut(inst, " ")
	if rest == "" {
		return mn, nil
	}
	var ops []string
	depth := 0
	start := 0
	for i, c := range rest {
		switch c {
		case '[':
			depth++
		case ']':
			depth--
		case ',':
			if depth == 0 {
				ops = append(ops, strings.TrimSpace(rest[start:i]))
				start = i + 1
			}
		}
	}
	return mn, append(ops, strings.TrimSpace(rest[start:]))
}

// memory parses a memory operand `qword ptr [base+disp]`; base is the
// 64-bit base register ("" when the operand is not memory).
func memory(op string) (base string, disp int, simple bool) {
	i, j := strings.IndexByte(op, '['), strings.LastIndexByte(op, ']')
	if i < 0 || j < i {
		return "", 0, false
	}
	addr := op[i+1 : j]
	parts := strings.FieldsFunc(addr, func(r rune) bool { return r == '+' || r == '-' })
	if len(parts) == 0 {
		return "", 0, false
	}
	base = reg64(parts[0])
	if len(parts) == 1 {
		return base, 0, true
	}
	if len(parts) == 2 {
		n, err := strconv.ParseInt(parts[1], 0, 64)
		if err == nil {
			if strings.Contains(addr, "-") {
				n = -n
			}
			return base, int(n), true
		}
	}
	return base, 0, false
}

func operandSize(op string) int {
	switch {
	case strings.HasPrefix(op, "byte"):
		return 1
	case strings.HasPrefix(op, "word"):
		return 2
	case strings.HasPrefix(op, "dword"):
		return 4
	case strings.HasPrefix(op, "xmmword"):
		return 16
	}
	return 8
}

const redZone = 128

func checkFunc(f Func, names map[string]bool, calleeSaved []string) (Interface, error) {
	itf := Interface{Name: f.Name, Labels: map[string]int{}}
	fail := func(i int, format string, args ...any) error {
		return fmt.Errorf("tal: %s: %s: %s", f.Name, instAt(f, i), fmt.Sprintf(format, args...))
	}
	labels := map[string]int{}
	for i, l := range f.Lines {
		if l.Label != "" {
			labels[l.Label] = i
		}
	}
	entry := state{regs: map[string]string{}, slots: map[int]string{}}
	for _, r := range calleeSaved {
		entry.regs[r] = "=" + r
	}
	at := map[int]state{0: entry}
	work := []int{0}
	saves := map[string]bool{}
	calls := map[string]bool{}
	frame := 0
	merge := func(i int, s state) error {
		if old, ok := at[i]; ok {
			if old.depth != s.depth {
				return fail(i, "stack types disagree at a join: depth %d and %d", old.depth, s.depth)
			}
			changed := false
			for _, r := range calleeSaved {
				if old.regs[r] != s.regs[r] && old.regs[r] != "" {
					old.regs[r] = ""
					changed = true
				}
			}
			for d, v := range old.slots {
				if s.slots[d] != v {
					delete(old.slots, d)
					changed = true
				}
			}
			if changed {
				work = append(work, i)
			}
			return nil
		}
		at[i] = s.clone()
		work = append(work, i)
		return nil
	}
	returns := func(i int, s state) error {
		if s.depth != 0 {
			return fail(i, "leaves the function with %d bytes on its stack", s.depth)
		}
		for _, r := range calleeSaved {
			if s.regs[r] != "="+r {
				return fail(i, "leaves the function with the callee-saved %s not restored", r)
			}
		}
		return nil
	}
	visited := map[int]bool{}
	for len(work) > 0 {
		start := work[len(work)-1]
		work = work[:len(work)-1]
		visited[start] = true
		s := at[start].clone()
		eax := ""
		for i := start; i < len(f.Lines); i++ {
			l := f.Lines[i]
			if l.Label != "" {
				if i != start {
					if err := merge(i, s); err != nil {
						return itf, err
					}
					break
				}
				itf.Labels[l.Label] = s.depth
				continue
			}
			mn, ops := operands(l.Inst)
			frame = max(frame, s.depth)
			// Stack accesses must stay inside the frame or the red zone.
			for _, op := range ops {
				if base, disp, simple := memory(op); base == "rsp" && mn != "lea" {
					if !simple {
						return itf, fail(i, "a computed stack address")
					}
					size := operandSize(op)
					if !f.Entry && (disp+size > s.depth || disp < -redZone) {
						return itf, fail(i, "stack access at rsp%+d outside the frame of %d bytes", disp, s.depth)
					}
				}
			}
			switch mn {
			case "push":
				s.depth += 8
				if r := reg64(ops[0]); r != "" {
					s.slots[s.depth] = s.regs[r]
					if s.regs[r] == "="+r {
						saves[r] = true
					}
				} else {
					s.slots[s.depth] = ""
				}
				continue
			case "pop":
				r := reg64(ops[0])
				if r == "" {
					return itf, fail(i, "pop into memory")
				}
				if s.depth < 8 {
					return itf, fail(i, "pop below the frame")
				}
				if _, ok := s.regs[r]; ok {
					s.regs[r] = s.slots[s.depth]
				}
				delete(s.slots, s.depth)
				s.depth -= 8
				continue
			case "ret":
				if err := returns(i, s); err != nil {
					return itf, err
				}
			case "syscall":
				if eax == "0xe7" || eax == "0x3c" {
					// exit_group or exit: the program ends here.
				} else {
					eax = ""
					continue
				}
			case "call":
				target := ops[0]
				if !names[target] {
					if reg64(target) != "" || strings.Contains(target, "[") {
						return itf, fail(i, "an indirect call")
					}
				}
				calls[target] = true
				eax = ""
				continue
			case "jmp":
				target := ops[0]
				if k, ok := labels[target]; ok {
					if err := merge(k, s); err != nil {
						return itf, err
					}
				} else if names[target] {
					// A tail call: the frame must be released first.
					if err := returns(i, s); err != nil {
						return itf, err
					}
					calls[target] = true
				} else {
					return itf, fail(i, "a jump without a static target")
				}
			default:
				if strings.HasPrefix(mn, "j") {
					k, ok := labels[ops[0]]
					if !ok {
						return itf, fail(i, "a conditional jump to %s, which is not a label of the function", ops[0])
					}
					if err := merge(k, s); err != nil {
						return itf, err
					}
					continue
				}
				if len(ops) > 0 && !noWrite[mn] {
					dst := reg64(ops[0])
					switch {
					case dst == "rsp":
						switch {
						case mn == "sub" && len(ops) == 2:
							n, err := strconv.ParseInt(ops[1], 0, 64)
							if err != nil {
								return itf, fail(i, "the stack pointer moves by a computed amount")
							}
							s.depth += int(n)
						case mn == "add" && len(ops) == 2:
							n, err := strconv.ParseInt(ops[1], 0, 64)
							if err != nil {
								return itf, fail(i, "the stack pointer moves by a computed amount")
							}
							if int(n) > s.depth && !f.Entry {
								return itf, fail(i, "releases %d bytes of a %d-byte frame", n, s.depth)
							}
							s.depth -= int(n)
						case mn == "lea":
							base, disp, simple := memory(ops[1])
							if base != "rsp" || !simple {
								return itf, fail(i, "the stack pointer is replaced")
							}
							s.depth -= disp
						default:
							if f.Entry && mn == "and" {
								continue // the startup code aligns the initial stack
							}
							return itf, fail(i, "the stack pointer is replaced")
						}
						continue
					case dst != "":
						if _, ok := s.regs[dst]; ok {
							s.regs[dst] = ""
						}
						if dst == "rax" {
							eax = ""
							if mn == "mov" && len(ops) == 2 {
								eax = ops[1]
							}
						}
					}
				}
				if mn == "xchg" && len(ops) == 2 {
					if r := reg64(ops[1]); r != "" {
						if _, ok := s.regs[r]; ok {
							s.regs[r] = ""
						}
					}
				}
				continue
			}
			break
		}
	}
	// Every instruction of the function must be reachable from its entry
	// with a stack type (no code the checker did not type).
	for i, l := range f.Lines {
		if l.Label != "" {
			if _, ok := at[i]; !ok {
				return itf, fail(i, "the label %s is unreachable from the entry", l.Label)
			}
		}
	}
	itf.Frame = frame
	for _, r := range calleeSaved {
		if saves[r] {
			itf.Saves = append(itf.Saves, r)
		}
	}
	for c := range calls {
		itf.Calls = append(itf.Calls, c)
	}
	sort.Strings(itf.Calls)
	if itf.Saves == nil {
		itf.Saves = []string{}
	}
	if itf.Calls == nil {
		itf.Calls = []string{}
	}
	return itf, nil
}

func instAt(f Func, i int) string {
	if i < len(f.Lines) {
		if f.Lines[i].Label != "" {
			return f.Lines[i].Label
		}
		return "`" + f.Lines[i].Inst + "`"
	}
	return "the end"
}

// Same reports whether two interface lists agree.
func Same(a, b []Interface) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Name != b[i].Name || a[i].Frame != b[i].Frame || !slices.Equal(a[i].Saves, b[i].Saves) || !slices.Equal(a[i].Calls, b[i].Calls) || len(a[i].Labels) != len(b[i].Labels) {
			return false
		}
		for k, v := range a[i].Labels {
			if b[i].Labels[k] != v {
				return false
			}
		}
	}
	return true
}
