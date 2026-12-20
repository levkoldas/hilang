package toolkit

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// replFuel bounds the interpreter steps one REPL evaluation may take.
const replFuel = 50_000_000

// replHelp lists the REPL's inputs.
const replHelp = `<declarations>   check them and add them to the session
<expression>     evaluate it and print its value (with its Display instance)
:type <expr>     show the expression's type
:{ … :}          a multi-line input
:decls           the session's declarations
:reset           forget the session's declarations
:quit            end the session`

// replSession is the environment of a hirepl session: a chain of
// modules repl::c1, repl::c2, …, each holding one accepted input and
// opening the one before it, pinned by its source hash. Pinned imports
// are sealed (core.checkedImport): each module of the chain is elaborated
// and checked once, so a new input elaborates only itself against the
// environment the chain already holds. The modules live in a session
// directory first on the module path.
type replSession struct {
	opt   compiler.Options
	dir   string
	n     int      // modules written: their names are fresh
	head  string   // the import of the newest module, "" when empty
	decls []string // the accepted declarations' texts
	names map[string]bool
}

func newReplSession(opt compiler.Options) (*replSession, error) {
	dir, err := os.MkdirTemp("", "hirepl-")
	if err != nil {
		return nil, err
	}
	if err := os.Mkdir(filepath.Join(dir, "repl"), 0o755); err != nil {
		return nil, errors.Join(err, os.RemoveAll(dir))
	}
	opt.ModulePath = append([]string{dir}, opt.ModulePath...)
	opt.SourcePath = "<repl>"
	return &replSession{opt: opt, dir: dir, names: map[string]bool{}}, nil
}

func (r *replSession) close() error { return os.RemoveAll(r.dir) }

func (r *replSession) reset() {
	r.head, r.decls, r.names = "", nil, map[string]bool{}
}

// header starts module name, opening the session's environment.
func (r *replSession) header(name string) string {
	return "module " + name + " where\n" + r.head
}

// replText is one input inside a generated module: the module's source,
// and where the input starts in it and how deep it is indented.
type replText struct {
	src    []byte
	hash   hash.Hash
	start  int
	end    int
	indent int
}

func indented(text, pad string) string {
	var b strings.Builder
	for _, l := range strings.Split(text, "\n") {
		b.WriteString(pad)
		b.WriteString(l)
		b.WriteByte('\n')
	}
	return b.String()
}

func newReplText(prefix, input, pad, suffix string) replText {
	body := indented(input, pad)
	src := []byte(prefix + body + suffix)
	return replText{src: src, hash: hash.Bytes(src), start: len(prefix), end: len(prefix) + len(body), indent: len(pad)}
}

// describe renders an error of checking t, its position relative to the
// input when it lies in it.
func (t replText) describe(err error) string {
	at := func(span ir.Span) string {
		if span.File != t.hash || int(span.Lo) < t.start || int(span.Lo) >= t.end {
			return ""
		}
		in := t.src[t.start:span.Lo]
		line := strings.Count(string(in), "\n") + 1
		col := utf8.RuneCount(in[strings.LastIndexByte(string(in), '\n')+1:]) - t.indent + 1
		return fmt.Sprintf("%d:%d: ", line, max(col, 1))
	}
	if errs := syntax.Errors(err); len(errs) > 0 {
		var parts []string
		for _, e := range errs {
			msg := e.Message
			if len(e.Expected) > 0 {
				msg += " (expected " + strings.Join(e.Expected, ", ") + ")"
			}
			parts = append(parts, at(e.Span)+msg)
		}
		return strings.Join(parts, "; ")
	}
	// A CORE diagnostic is located in the input, or (in the code the
	// REPL wraps around it) stands without the module's offsets.
	var cd core.Diagnostic
	if errors.As(err, &cd) {
		return at(cd.Span) + cd.Message
	}
	return err.Error()
}

func (r *replSession) resolver() core.Resolver {
	return compiler.ModuleResolver(compiler.Imports{Dirs: r.opt.ModulePath}, nil)
}

// check elaborates and kernel-checks the module of t.
func (r *replSession) check(t replText) (core.ModuleData, error) {
	f, err := syntax.Parse(t.src, t.hash)
	if err != nil {
		return core.ModuleData{}, err
	}
	m, err := core.ElaborateParsed(f, r.resolver())
	if err != nil {
		return core.ModuleData{}, err
	}
	return core.CheckAndDecode(m, nil)
}

// isExpression reports whether input parses as an expression, in the
// layout evalText gives it. An input is classified as an expression
// first: a declaration never parses as one, while the generic feature
// declarations (any keyword followed by a body, such as `let x = e in
// x`) would take most expressions.
func isExpression(input string) bool {
	t := newReplText("module repl::probe where\n  fn main : Int\n    = let it =\n", input, "        ", "      in 0\n")
	f, err := syntax.Parse(t.src, t.hash)
	return err == nil && len(f.Decls) == 1
}

// declare checks input's declarations against the session and adds them
// to it, returning a line per declaration.
func (r *replSession) declare(input string) ([]string, error) {
	r.n++
	name := fmt.Sprintf("repl::c%d", r.n)
	t := newReplText(r.header(name), input, "  ", "")
	f, err := syntax.Parse(t.src, t.hash)
	if err != nil {
		return nil, errors.New(t.describe(err))
	}
	var fresh []string
	for _, d := range f.Decls {
		names := []string{d.Name}
		for _, c := range d.Ctors {
			names = append(names, c.Name)
		}
		for _, n := range names {
			if n != "" && r.names[n] {
				return nil, fmt.Errorf("%s is already defined in this session (:reset forgets the session)", n)
			}
			fresh = append(fresh, n)
		}
	}
	// The module is checked as the import of a probe, which seals it:
	// the next inputs import it without elaborating it again.
	file := filepath.Join(r.dir, "repl", fmt.Sprintf("c%d.hi", r.n))
	if err := os.WriteFile(file, t.src, 0o644); err != nil {
		return nil, err
	}
	use := fmt.Sprintf("  @[open] import %s hash %q\n", name, t.hash)
	md, err := r.check(newReplText("module repl::probe where\n"+use, "", "", ""))
	if err != nil {
		return nil, errors.Join(errors.New(t.describe(err)), os.Remove(file))
	}
	r.head = use
	r.decls = append(r.decls, input)
	for _, n := range fresh {
		r.names[n] = true
	}
	var out []string
	for i := range md.Decls {
		d := &md.Decls[i]
		short, ok := strings.CutPrefix(d.Name, name+"::")
		if !ok {
			continue
		}
		switch d.Kind {
		case "fn", "theorem", "lemma":
			out = append(out, short+" : "+d.Signature().String())
		default:
			out = append(out, d.Kind+" "+short)
		}
	}
	return out, nil
}

// evalText is the module evaluating expr as `it`, then rest.
func (r *replSession) evalText(expr, rest string) replText {
	return newReplText(r.header("repl::eval")+"  fn main : Int\n    = let it =\n", expr, "        ", "      in "+rest+"\n")
}

// typeOf is the type of expr in the session.
func (r *replSession) typeOf(expr string) (*core.Term, error) {
	t := r.evalText(expr, "0")
	md, err := r.check(t)
	if err != nil {
		return nil, errors.New(t.describe(err))
	}
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Name == "main" && d.Body != nil && d.Body.Kind == core.KLet && len(d.Body.Binds) > 0 {
			return d.Body.Binds[0].Type, nil
		}
	}
	return nil, errors.New("the elaborated entry does not bind the expression")
}

// isUnit reports whether t is the unit type, whose value is not printed.
func isUnit(t *core.Term) bool {
	s := t.String()
	return s == "()" || s == "Unit"
}

// eval runs expr under the reference interpreter and returns what it
// wrote to standard output, ended by its value printed by its Display
// instance (std::io::println); a unit value is not printed.
func (r *replSession) eval(expr string) (string, error) {
	typ, err := r.typeOf(expr)
	if err != nil {
		return "", err
	}
	t := r.evalText(expr, "0")
	if !isUnit(typ) {
		t = r.evalText(expr, "let printed = std::io::println it in 0")
		if _, err := r.check(t); err != nil {
			return "", fmt.Errorf("a value of type %s cannot be printed: %s (an instance of Display %s prints it)", typ, t.describe(err), typ)
		}
	}
	res, rep, err := compiler.Interpret(t.src, r.opt, nil, replFuel, nil)
	if err != nil {
		return "", errors.New(describeReplFailure(rep.Diagnostics, err))
	}
	out := string(res.Stdout)
	if res.Trapped {
		out += "trap\n"
	}
	return strings.TrimSuffix(out, "\n"), nil
}

// describeReplFailure is the message of an evaluation that failed after
// checking: its located error diagnostics, or err.
func describeReplFailure(diags []string, err error) string {
	var msgs []string
	for _, l := range diags {
		if d := ParseDiagnosticLine(l, "E.REPL"); d.Severity == "error" {
			msgs = append(msgs, d.Code+": "+d.Message)
		}
	}
	if len(msgs) == 0 {
		return err.Error()
	}
	return strings.Join(msgs, "; ")
}

// runHirepl runs a session: declarations join the environment once they
// check, expressions are evaluated under the backend's reference
// interpreter and printed. Each response is written as soon as it is
// known; with --json the responses are the result's output instead.
func runHirepl(ctx *Context) Result {
	r, err := newReplSession(CompilerOptions(ctx.Flags))
	if err != nil {
		ctx.Error("E.IO", err.Error())
		return Result{Code: ExitInternal}
	}
	jsonOut := ctx.Flags.Bool("json")
	interactive := false
	if f, ok := ctx.Stdin.(*os.File); ok && !jsonOut {
		if st, err := f.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
			interactive = true
		}
	}
	var lines []string
	respond := func(text string) {
		if text == "" {
			return
		}
		lines = append(lines, strings.Split(text, "\n")...)
		if !jsonOut {
			fmt.Fprintln(ctx.Stdout, text)
		}
	}
	evaluations, failures := 0, 0
	fail := func(err error) {
		failures++
		respond("error: " + err.Error())
	}
	prompt := func(p string) {
		if interactive {
			fmt.Fprint(ctx.Stdout, p)
		}
	}
	in := bufio.NewScanner(ctx.Stdin)
	in.Buffer(make([]byte, 0, 4096), 1<<20)
	var block []string
	inBlock := false
	quit := false
	for prompt("> "); !quit && in.Scan(); {
		line := in.Text()
		if inBlock {
			if strings.TrimSpace(line) != ":}" {
				block = append(block, line)
				prompt("| ")
				continue
			}
			inBlock = false
			line = strings.Join(block, "\n")
			block = nil
		} else {
			line = strings.TrimSpace(line)
		}
		switch cmd, arg, _ := strings.Cut(line, " "); {
		case line == "" || strings.HasPrefix(line, "//"):
		case line == ":{":
			inBlock = true
			prompt("| ")
			continue
		case line == ":quit" || line == ":exit":
			quit = true
			continue
		case line == ":help":
			respond(replHelp)
		case line == ":decls":
			respond(strings.Join(r.decls, "\n"))
		case line == ":reset":
			r.reset()
		case cmd == ":type":
			typ, err := r.typeOf(strings.TrimSpace(arg))
			if err != nil {
				fail(err)
				break
			}
			respond(strings.TrimSpace(arg) + " : " + typ.String())
		case strings.HasPrefix(line, ":"):
			fail(fmt.Errorf("unknown command %s (:help lists them)", cmd))
		case isExpression(line):
			evaluations++
			out, err := r.eval(line)
			if err != nil {
				fail(err)
				break
			}
			respond(out)
		default:
			defined, err := r.declare(line)
			if err != nil {
				fail(err)
				break
			}
			respond(strings.Join(defined, "\n"))
		}
		prompt("> ")
	}
	if inBlock {
		fail(errors.New("the input ended inside a :{ block"))
	}
	if err := errors.Join(in.Err(), r.close()); err != nil {
		ctx.Error("E.IO", err.Error())
		return Result{Code: ExitInternal, Data: map[string]any{"evaluations": evaluations, "failures": failures, "output": lines}}
	}
	code := ExitOK
	if failures > 0 {
		code = ExitError
	}
	return Result{Code: code, Data: map[string]any{"evaluations": evaluations, "failures": failures, "output": lines}}
}
