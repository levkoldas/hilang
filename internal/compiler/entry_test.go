package compiler

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// entryRunner is how a target's executables run here: natively, under
// qemu-user or under node's WASI implementation; nil when this machine
// cannot run them.
func entryRunner(t *testing.T, target string) []string {
	t.Helper()
	switch target {
	case "x86_64-unknown-linux-gnu":
		if runtime.GOARCH == "amd64" && runtime.GOOS == "linux" {
			return []string{}
		}
	case "aarch64-unknown-linux-gnu", "riscv64-unknown-linux-gnu":
		emulator := map[string]string{"aarch64-unknown-linux-gnu": "qemu-aarch64", "riscv64-unknown-linux-gnu": "qemu-riscv64"}[target]
		if path, err := exec.LookPath(emulator); err == nil {
			return []string{path}
		}
	case "wasm32-wasi", "wasm64-wasi":
		node, err := exec.LookPath("node")
		if err != nil {
			return nil
		}
		shim := filepath.Join(t.TempDir(), "run.js")
		// The command line after the module is the program's: the module
		// path is its argv[0].
		if err := os.WriteFile(shim, []byte(`const fs = require('fs');
const { WASI } = require('node:wasi');
const wasi = new WASI({ version: 'preview1', args: process.argv.slice(2), returnOnExit: true });
WebAssembly.instantiate(fs.readFileSync(process.argv[2]), wasi.getImportObject())
  .then(({ instance }) => process.exit(wasi.start(instance)));
`), 0o644); err != nil {
			t.Fatal(err)
		}
		return []string{node, "--no-warnings", shim}
	}
	return nil
}

// entryTargets are the targets the entry ABI covers, with their CPUs.
var entryTargets = []struct{ triple, cpu string }{
	{"x86_64-unknown-linux-gnu", "x86-64"},
	{"aarch64-unknown-linux-gnu", "armv8-a"},
	{"riscv64-unknown-linux-gnu", "rv64gc"},
	{"wasm32-wasi", ""},
	{"wasm64-wasi", ""},
}

type entryRun struct {
	args           []string
	stdin          string
	stdout, stderr string
	exit           int
}

// runEntry compiles src for every target this machine can run and checks
// each run.
func runEntry(t *testing.T, name string, src []byte, runs []entryRun) {
	t.Helper()
	for _, target := range entryTargets {
		t.Run(target.triple, func(t *testing.T) {
			t.Parallel()
			runner := entryRunner(t, target.triple)
			if runner == nil {
				t.Skipf("%s programs do not run on this machine", target.triple)
			}
			out, rep, err := Compile(src, Options{Target: target.triple, TargetCPU: target.cpu, Emit: "elf", Solver: "z3", SourcePath: name})
			if err != nil {
				t.Fatalf("%v (%v)", err, rep.Diagnostics)
			}
			path := filepath.Join(t.TempDir(), "prog")
			writeExecutable(t, path, out)
			for _, r := range runs {
				argv := append(append(append([]string{}, runner...), path), r.args...)
				cmd := exec.Command(argv[0], argv[1:]...)
				cmd.Stdin = strings.NewReader(r.stdin)
				var stdout, stderr bytes.Buffer
				cmd.Stdout, cmd.Stderr = &stdout, &stderr
				err := cmd.Run()
				code := 0
				if ee, ok := err.(*exec.ExitError); ok {
					code = ee.ExitCode()
				} else if err != nil {
					t.Fatal(err)
				}
				if code != r.exit || stdout.String() != r.stdout || stderr.String() != r.stderr {
					t.Errorf("%s %q: exit %d, stdout %q, stderr %q; want %d, %q, %q",
						name, r.args, code, stdout.String(), stderr.String(), r.exit, r.stdout, r.stderr)
				}
			}
		})
	}
}

func testdataSource(t *testing.T, file string) []byte {
	t.Helper()
	src, err := os.ReadFile("../../testdata/" + file)
	if err != nil {
		t.Fatal(err)
	}
	return src
}

// An entry taking List String gets the command-line arguments after the
// program name as std strings.
func TestEntryEchoArgs(t *testing.T) {
	t.Parallel()
	runEntry(t, "echo_args.hi", testdataSource(t, "echo_args.hi"), []entryRun{
		{args: []string{"a", "bb", "c d", "é"}, stdout: "a bb c d é\n"},
		{stdout: "\n"},
	})
}

// An entry taking Array String gets the arguments after the program name
// as one array of strings.
func TestEntryArrayArgs(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::echo_array where
  fn loop (args : Array String) (i : Int) : () ! {Io}
    decreases array_len args - i
    = if i ≥ array_len args then () else
        let u = (if i > 0 then print " " else ()) in
        let v = print (array_get args i) in loop args (i + 1)

  fn main (args : Array String) : () = let u = loop args 0 in println (array_len args)
`)
	runEntry(t, "echo_array.hi", src, []entryRun{
		{args: []string{"a", "bb", "c d"}, stdout: "a bb c d3\n"},
		{stdout: "0\n"},
	})
}

// One print/println for every Display type, each use resolved to its
// instance: strings, integers, booleans and lists of them.
func TestDisplayPrintln(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::display where
  fn count (n : Nat) : Nat = n

  fn main : () =
    let a = println "s" in
    let b = println 42 in
    let c = println (count 3) in
    let d = println false in
    let e = println (Cons 1 (Cons 2 (Cons 3 Nil))) in
    let f = println (Cons "x" Nil) in
    println (Cons (Cons true Nil) Nil)
`)
	runEntry(t, "display.hi", src, []entryRun{{stdout: "s\n42\n3\nfalse\n[1, 2, 3]\n[x]\n[[true]]\n"}})
}

// Arrays of Float and String elements.
func TestArrayElementTypes(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::typed_arrays where
  fn fillF (1 a : Array Float) (i : Int) (n : Int) : Array Float
    decreases n - i
    = if i ≥ n then a else fillF (array_set a i (float_of_int i * 0.5)) (i + 1) n

  fn sumF (a : Array Float) (i : Int) (n : Int) (acc : Float) : Float
    decreases n - i
    = if i ≥ n then acc else sumF a (i + 1) n (acc + array_get a i)

  fn main : Int =
    let xs = fillF (array_new 10 0.0) 0 10 in
    let ns = array_set (array_new 2 "") 1 "world" in
    let u = println (array_get ns 1) in
    int_of_float (sumF xs 0 10 0.0)
`)
	runEntry(t, "typed_arrays.hi", src, []entryRun{{stdout: "world\n", exit: 22}})
}

// A stencil over a linear array: each update reads its neighbours in the
// same expression (borrowed reads before the consuming in-place update).
func TestArrayStencilReadsThenUpdates(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::stencil where
  fn smooth (1 a : Array Int) (i : Int) (n : Int) : Array Int
    decreases n - i
    = if i ≥ n - 1 then a else smooth (array_set a i (array_get a (i - 1) + array_get a (i + 1))) (i + 1) n

  fn init (1 a : Array Int) (i : Int) (n : Int) : Array Int
    decreases n - i
    = if i ≥ n then a else init (array_set a i i) (i + 1) n

  fn main : Int = let a = smooth (init (array_new 8 0) 0 8) 1 8 in array_get a 6
`)
	runEntry(t, "stencil.hi", src, []entryRun{{exit: 27}})
}

// Standard input read to its end in chunks and written out again: a
// prompt-free cat, larger than the output buffer.
func TestIOCatStdin(t *testing.T) {
	t.Parallel()
	big := strings.Repeat("0123456789abcdef\n", 20000) // 340 000 bytes
	runEntry(t, "cat_stdin.hi", testdataSource(t, "cat_stdin.hi"), []entryRun{
		{stdin: "line 1\nline 2\n", stdout: "line 1\nline 2\n"},
		{stdin: "", stdout: ""},
		{stdin: big, stdout: big},
	})
}

// A Unit entry exits 0; buffered standard output is written at exit,
// standard error at once.
func TestEntryUnitResult(t *testing.T) {
	t.Parallel()
	runEntry(t, "unit_main.hi", testdataSource(t, "unit_main.hi"), []entryRun{
		{stdout: "sum\n42\n", stderr: "done\n"},
	})
}

// A Result entry exits with Ok's Int value and reports Err's message on
// standard error with status 1.
func TestEntryExitCode(t *testing.T) {
	t.Parallel()
	runEntry(t, "exit_code.hi", testdataSource(t, "exit_code.hi"), []entryRun{
		{args: []string{"abcd"}, exit: 4},
		{args: []string{""}, exit: 0},
		{exit: 1, stderr: "usage: exit_code WORD\n"},
	})
}

// An uncaught throw writes the pending output before its message.
func TestIOFlushBeforeThrow(t *testing.T) {
	t.Parallel()
	runEntry(t, "flush_throw.hi", testdataSource(t, "flush_throw.hi"), []entryRun{
		{stdout: "before\n", stderr: "boom\n", exit: 1},
	})
}

// A trap (here an out-of-bounds read, 70) writes the pending output
// before it exits.
func TestIOFlushBeforeTrap(t *testing.T) {
	t.Parallel()
	runEntry(t, "flush_trap.hi", testdataSource(t, "flush_trap.hi"), []entryRun{
		{stdout: "before\n", exit: 70},
	})
}

// Int and Nat parameters read their arguments in decimal: absent ones are
// 0, malformed ones and negative Nats exit 64, out-of-range ones 74.
func TestArgvIntegerParameters(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::ints where
  fn main (a : Int) (b : Nat) : Int = a * 10 + b
`)
	runEntry(t, "ints.hi", src, []entryRun{
		{exit: 0},
		{args: []string{"3"}, exit: 30},
		{args: []string{"3", "4"}, exit: 34},
		{args: []string{"-2", "5"}, exit: 241}, // −15 mod 256
		{args: []string{"3", "-0"}, exit: 30},
		{args: []string{"x", "1"}, exit: 64},
		{args: []string{"12a"}, exit: 64},
		{args: []string{"-"}, exit: 64},
		{args: []string{""}, exit: 64},
		{args: []string{"3", "-1"}, exit: 64},
		{args: []string{"99999999999999999999"}, exit: 74},
		{args: []string{"-9223372036854775808"}, exit: 74}, // a * 10 overflows
	})
}

// The refinements of Int and Nat parameters are checked on the parsed
// arguments: one that does not hold exits 64, whatever the value, and a
// refinement may name another parameter.
func TestArgvRefinedParameters(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::refined where
  fn main (a : {v : Int | v ≥ 0 - 5 ∧ v ≤ 9}) (b : {w : Nat | w + a ≤ 10}) : Int = a * 10 + b
`)
	runEntry(t, "refined.hi", src, []entryRun{
		{exit: 0},
		{args: []string{"3", "4"}, exit: 34},
		{args: []string{"-5", "15"}, exit: 221}, // −35 mod 256
		{args: []string{"10"}, exit: 64},
		{args: []string{"-6"}, exit: 64},
		{args: []string{"3", "8"}, exit: 64},
		{args: []string{"9223372036854775807"}, exit: 64},
	})
}

// A refinement is decided exactly, beyond the range of a word: 3·x
// exceeds MaxInt from x = 3074457345618258603 on. The body is constant
// once the refinement is assumed (x > 0 holds), yet the argument is still
// parsed and checked.
func TestArgvRefinementIsExact(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::exact where
  fn main (x : {v : Int | 3 * v > 9223372036854775807}) : Int = if x > 0 then 7 else 8
`)
	runEntry(t, "exact.hi", src, []entryRun{
		{args: []string{"3074457345618258603"}, exit: 7},
		{args: []string{"9223372036854775807"}, exit: 7},
		{args: []string{"3074457345618258602"}, exit: 64},
		{args: []string{"-3074457345618258603"}, exit: 64},
	})
}

// An entry whose result is a constant still parses its arguments: a
// malformed one or a negative Nat exits 64 at every optimization level.
func TestArgvParsedForConstantEntry(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::constant where
  fn main (a : Int) (b : Nat) : Int = 7
`)
	runEntry(t, "constant.hi", src, []entryRun{
		{exit: 7},
		{args: []string{"3", "4"}, exit: 7},
		{args: []string{"x"}, exit: 64},
		{args: []string{"3", "-1"}, exit: 64},
		{args: []string{"99999999999999999999"}, exit: 74},
	})
}

// A result whose word is an address (boxed data) exits 0 on every target;
// an enumeration exits with its tag. Without a main, the entry is the
// first function the entry ABI admits: not `first`, which takes a P.
func TestEntryResultStatus(t *testing.T) {
	t.Parallel()
	boxed := []byte(`module example::boxed where
  data P where
    MkP : Int -> Int -> P

  total fn first (p : P) : Int = match p with
    | MkP a b => a

  total fn pair : P = MkP 41 42
`)
	runEntry(t, "boxed.hi", boxed, []entryRun{{exit: 0}})
	enum := []byte(`module example::enum where
  data C where
    R : C
    G : C
    B : C

  total fn main (n : Int) : C = if n > 0 then B else G
`)
	runEntry(t, "enum.hi", enum, []entryRun{{exit: 1}, {args: []string{"1"}, exit: 2}})
}

// A handler of Io replaces the default one: nothing reaches the
// descriptors.
func TestIOHandlerReplacesDefault(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::silent where
  @[open] import std::io

  handler silent : Io where
    op write fd s => resume k ()
    op writeInt fd n => resume k ()
    op read fd n => resume k ""
    op readAll fd => resume k ""

  fn main : Int = handle silent with (let u = println "hidden" in 3)
`)
	runEntry(t, "silent.hi", src, []entryRun{{exit: 3}})
}

// std::io is opened by the prelude: println needs no import.
func TestIOThroughPrelude(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::prelude_io where
  fn main : () = println "hi"
`)
	runEntry(t, "prelude_io.hi", src, []entryRun{{stdout: "hi\n"}})
}

// A module's own effect named Io shadows the prelude's: its operation is
// the module's, handled by the module's handler.
func TestIOUserEffectShadowsPrelude(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::own_io where
  effect Io { foo : Int -> Int }

  handler h : Io where
    op foo x => resume k (x + 1)

  fn main : Int = handle h with perform foo(3)
`)
	runEntry(t, "own_io.hi", src, []entryRun{{exit: 4}})
}

// An entry the ABI cannot call is rejected before code generation.
func TestEntryRejectsUnsupportedParameter(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::badentry where
  fn main (b : Bool) : Int = if b then 1 else 0
`)
	_, _, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", TargetCPU: "x86-64", Emit: "elf", Solver: "z3"})
	if err == nil || !strings.HasPrefix(err.Error(), "E.ENTRY: ") || !strings.Contains(err.Error(), "an entry takes Int or Nat arguments, refined or not, or one Array String or List String") {
		t.Fatalf("error %v", err)
	}
}
