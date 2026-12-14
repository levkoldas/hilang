// Package toolkit implements the shared command-line surface for every HILANG
// tool. It provides deterministic flag parsing, structured JSON diagnostics,
// stable exit codes, and a registry of real tool implementations.
package toolkit

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/compiler"
)

// Exit codes used by the toolchain. Codes 1-4 are shared; individual tools map
// their documented failure classes onto them (see toolExit).
const (
	ExitOK       = 0
	ExitError    = 1
	ExitProof    = 2
	ExitTarget   = 3
	ExitInternal = 4
)

// FlagKind distinguishes value-taking and boolean options.
type FlagKind uint8

const (
	FlagBool FlagKind = iota
	FlagValue
	FlagList
)

// Option describes one command-line option. Name is given without dashes.
type Option struct {
	Name    string
	Short   string
	Kind    FlagKind
	Default string
	Help    string
}

// Flags is the parsed command line.
type Flags struct {
	spec  []Option
	byN   map[string]*Option
	byS   map[string]*Option
	vals  map[string]string
	list  map[string][]string
	bools map[string]bool
	used  map[string]bool
	args  []string
}

func newFlags(spec []Option) *Flags {
	f := &Flags{
		spec: spec, byN: map[string]*Option{}, byS: map[string]*Option{},
		vals: map[string]string{}, list: map[string][]string{},
		bools: map[string]bool{}, used: map[string]bool{},
	}
	for i := range spec {
		o := &spec[i]
		f.byN[o.Name] = o
		if o.Short != "" {
			f.byS[o.Short] = o
		}
		switch o.Kind {
		case FlagBool:
			f.bools[o.Name] = o.Default == "true"
		case FlagList:
			if o.Default != "" {
				f.list[o.Name] = []string{o.Default}
			}
		default:
			f.vals[o.Name] = o.Default
		}
	}
	return f
}

// Used reports whether name was supplied explicitly on the command line.
func (f *Flags) Used(name string) bool { return f.used[name] }

// ParseFlags parses args according to spec. Values may be written as
// --name=value, --name value, or -s value. Unknown options are errors.
func ParseFlags(spec []Option, args []string) (*Flags, error) {
	f := newFlags(spec)
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			f.args = append(f.args, args[i+1:]...)
			break
		}
		var o *Option
		var inline string
		hasInline := false
		if strings.HasPrefix(arg, "--") {
			name := strings.TrimPrefix(arg, "--")
			if k := strings.IndexByte(name, '='); k >= 0 {
				inline, hasInline = name[k+1:], true
				name = name[:k]
			}
			o = f.byN[name]
			if o == nil {
				return nil, fmt.Errorf("unknown flag: --%s", name)
			}
		} else if strings.HasPrefix(arg, "-") && len(arg) > 1 {
			name := strings.TrimPrefix(arg, "-")
			if k := strings.IndexByte(name, '='); k >= 0 {
				inline, hasInline = name[k+1:], true
				name = name[:k]
			}
			if len(name) == 1 {
				o = f.byS[name]
			}
			if o == nil {
				return nil, fmt.Errorf("unknown flag: -%s", name)
			}
		} else {
			f.args = append(f.args, arg)
			continue
		}
		f.used[o.Name] = true
		switch o.Kind {
		case FlagBool:
			if hasInline {
				v, err := strconv.ParseBool(inline)
				if err != nil {
					return nil, fmt.Errorf("invalid boolean for --%s: %s", o.Name, inline)
				}
				f.bools[o.Name] = v
			} else {
				f.bools[o.Name] = true
			}
		case FlagList:
			v := inline
			if !hasInline {
				if i+1 >= len(args) || strings.HasPrefix(args[i+1], "-") {
					return nil, fmt.Errorf("missing value for --%s", o.Name)
				}
				i++
				v = args[i]
			}
			f.list[o.Name] = append(f.list[o.Name], v)
		default:
			v := inline
			if !hasInline {
				if i+1 >= len(args) || strings.HasPrefix(args[i+1], "-") {
					return nil, fmt.Errorf("missing value for --%s", o.Name)
				}
				i++
				v = args[i]
			}
			f.vals[o.Name] = v
		}
	}
	return f, nil
}

// String returns the value of a value flag.
func (f *Flags) String(name string) string { return f.vals[name] }

// Bool returns the value of a boolean flag.
func (f *Flags) Bool(name string) bool { return f.bools[name] }

// Int returns the integer value of a flag; invalid values return fallback.
func (f *Flags) Int(name string) int {
	v, err := strconv.Atoi(f.vals[name])
	if err != nil {
		return 0
	}
	return v
}

// Strings returns all values of a list flag.
func (f *Flags) Strings(name string) []string {
	out := append([]string(nil), f.list[name]...)
	return out
}

// Has reports whether the flag was explicitly supplied.
func (f *Flags) Has(name string) bool { return f.used[name] }

// Args returns positional arguments.
func (f *Flags) Args() []string { return append([]string(nil), f.args...) }

// AllOptions returns the flag specification in deterministic order.
func (f *Flags) AllOptions() []Option { return append([]Option(nil), f.spec...) }

// Context is the execution environment handed to each tool implementation.
type Context struct {
	Tool        string
	Flags       *Flags
	Stdout      io.Writer
	Stderr      io.Writer
	Stdin       io.Reader
	Dir         string
	Diagnostics []Diagnostic
}

// Diag records a structured diagnostic for emission on stderr.
func (c *Context) Diag(d Diagnostic) { c.Diagnostics = append(c.Diagnostics, d) }

// Error records an error diagnostic.
func (c *Context) Error(code, message string) {
	c.Diag(NewDiagnostic("error", code, Span{}, message))
}

// Warn records a warning diagnostic.
func (c *Context) Warn(code, message string) {
	c.Diag(NewDiagnostic("warning", code, Span{}, message))
}

// Info records an informational diagnostic.
func (c *Context) Info(code, message string) {
	c.Diag(NewDiagnostic("info", code, Span{}, message))
}

// Result is the outcome of a tool invocation.
type Result struct {
	Code        int
	Text        string
	Data        any
	Diagnostics []Diagnostic
}

// Command is one tool binary's implementation.
type Command struct {
	Name    string
	Summary string
	Options []Option
	Run     func(*Context) Result
}

var commands = map[string]Command{}

// Register adds a tool implementation to the shared registry.
func Register(c Command) {
	if _, exists := commands[c.Name]; exists {
		panic("toolkit: duplicate command " + c.Name)
	}
	commands[c.Name] = c
}

// CommandNames returns every registered tool name in sorted order.
func CommandNames() []string {
	out := make([]string, 0, len(commands))
	for n := range commands {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// Lookup returns a tool implementation by name.
func Lookup(name string) (Command, bool) { c, ok := commands[name]; return c, ok }

// commonOptions are accepted by every tool.
func commonOptions() []Option {
	return []Option{
		{Name: "help", Short: "h", Kind: FlagBool, Help: "print usage"},
		{Name: "version", Kind: FlagBool, Help: "print toolchain version"},
		{Name: "json", Kind: FlagBool, Help: "emit a structured JSON report on stdout"},
		{Name: "quiet", Kind: FlagBool, Help: "suppress human-readable output and info and warning diagnostics (errors are still printed)"},
		{Name: "verbose", Kind: FlagBool, Help: "include detailed facts in diagnostics"},
	}
}

func usage(w io.Writer, c Command) {
	fmt.Fprintf(w, "Usage: %s [options] %s\n\n%s\n\nOptions:\n", c.Name, operands(c), c.Summary)
	all := append([]Option{}, commonOptions()...)
	all = append(all, c.Options...)
	for _, o := range all {
		label := "--" + o.Name
		if o.Short != "" {
			label += ", -" + o.Short
		}
		switch o.Kind {
		case FlagBool:
		case FlagList:
			label += "=<value>"
		default:
			label += "=<value>"
		}
		fmt.Fprintf(w, "  %-32s %s", label, o.Help)
		if o.Default != "" {
			fmt.Fprintf(w, " (default: %s)", o.Default)
		}
		fmt.Fprintln(w)
	}
}

func operands(c Command) string {
	switch c.Name {
	case "hic":
		return "<source.hi> [...]"
	case "himanifest":
		return "verify|show <artifact>"
	case "hitest", "hifmt", "hilint", "hidoc", "hils", "hidap", "hirepl", "hibuild":
		return "[<path>]"
	default:
		return "[<path> ...]"
	}
}

// RunTool executes a tool by name and returns its process exit code.
func RunTool(name string, args []string) int {
	cmd, ok := Lookup(name)
	if !ok {
		b, _ := json.Marshal([]Diagnostic{NewDiagnostic("error", "E.CLI.UNKNOWN_TOOL", Span{}, "unknown tool: "+name)})
		fmt.Fprintln(os.Stderr, string(b))
		return ExitInternal
	}
	spec := append([]Option{}, commonOptions()...)
	spec = append(spec, cmd.Options...)
	f, err := ParseFlags(spec, args)
	if err != nil {
		b, _ := json.Marshal([]Diagnostic{NewDiagnostic("error", "E.CLI.FLAGS", Span{}, err.Error())})
		fmt.Fprintln(os.Stderr, string(b))
		return ExitError
	}
	if f.Bool("help") {
		usage(os.Stdout, cmd)
		return ExitOK
	}
	if f.Bool("version") {
		fmt.Fprintln(os.Stdout, compiler.Version)
		return ExitOK
	}
	ctx := &Context{Tool: name, Flags: f, Stdout: os.Stdout, Stderr: os.Stderr, Stdin: os.Stdin, Dir: cwd()}
	code, err := invoke(cmd, ctx)
	if err != nil {
		ctx.Diag(NewDiagnostic("error", "E.INTERNAL", Span{}, err.Error()))
		if code == ExitOK {
			code = ExitInternal
		}
	}
	shown := ctx.Diagnostics
	if f.Bool("quiet") {
		// --quiet keeps the errors only.
		shown = nil
		for _, d := range ctx.Diagnostics {
			if d.Severity == "error" || d.Severity == "" {
				shown = append(shown, d)
			}
		}
	}
	emitDiagnostics(ctx.Stderr, shown)
	return code
}

func invoke(cmd Command, ctx *Context) (code int, err error) {
	defer func() {
		if r := recover(); r != nil {
			code = ExitInternal
			err = errors.New(fmt.Sprint(r))
		}
	}()
	res := cmd.Run(ctx)
	code = res.Code
	ctx.Diagnostics = append(ctx.Diagnostics, res.Diagnostics...)
	if res.Text != "" && !ctx.Flags.Bool("quiet") && !ctx.Flags.Bool("json") {
		fmt.Fprint(ctx.Stdout, res.Text)
	}
	if ctx.Flags.Bool("json") && ctx.Stdout != nil {
		report := map[string]any{
			"tool":        ctx.Tool,
			"status":      code == ExitOK,
			"exitCode":    code,
			"diagnostics": ctx.Diagnostics,
		}
		if res.Data != nil {
			report["data"] = res.Data
		}
		enc := json.NewEncoder(ctx.Stdout)
		enc.SetEscapeHTML(false)
		if e := enc.Encode(report); e != nil && err == nil {
			err = e
		}
	}
	return code, err
}

func cwd() string {
	d, err := os.Getwd()
	if err != nil {
		return "."
	}
	return d
}
