package compiler

import (
	"bytes"
	"debug/elf"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
)

// separateLib exports a first-order function (scale), one whose body
// handles an effect with the library's own handler (tally), one
// performing native I/O (report) and a higher-order one taking its
// closure by the closure ABI (twice); count performs an effect its caller
// handles, so importers instantiate it.
const separateLib = `module geom::util where
  effect Counter { bump : Int -> Int }

  handler double : Counter where
    op bump x => resume k (x * 2)

  total fn twice (f : Int -> Int) (x : Int) : Int
    = f (f x)

  total fn count (x : Int) : Int ! {Counter}
    = perform bump(x) + perform bump(x + 1)

  total fn scale (x : Int) : Int
    = x * 3

  total fn tally (n : Int) : Int
    = handle double with count n

  fn report (x : Int) : () ! {Io}
    = println x
`

const separateMain = `module app::main where
  import geom::util

  handler inc : Counter where
    op bump x => resume k (x + 1)

  fn main : Int ! {Io}
    = let a = geom::util::twice (fn (y : Int) => geom::util::scale y + 1) 2 in
      let b = handle inc with geom::util::count 5 in
      let c = geom::util::tally 4 in
      let shown = geom::util::report (a + b + c) in
      a + b + c
`

// A program calling a separately compiled library's higher-order and
// effectful functions behaves exactly as its whole-program build: the same
// exit status and output. The library object exports its first-order
// functions, including one handling an effect internally, and its
// higher-order one, and leaves the caller-handled one to be instantiated
// by importers.
func TestSeparateCompilationMatchesWholeProgram(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("runs x86-64 Linux executables")
	}
	dir := t.TempDir()
	lib := filepath.Join(dir, "lib")
	if err := os.MkdirAll(filepath.Join(lib, "geom"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(lib, "geom", "util.hi"), []byte(separateLib), 0o644); err != nil {
		t.Fatal(err)
	}
	opt := Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "kernel", ModulePath: []string{lib}, SourcePath: "main.hi"}
	run := func(name string, opt Options) (int, []byte) {
		out, rep, err := Compile([]byte(separateMain), opt)
		if err != nil {
			t.Fatalf("%s build: %v (%v)", name, err, rep.Diagnostics)
		}
		path := filepath.Join(dir, name)
		writeExecutable(t, path, out)
		cmd := exec.Command(path)
		var stdout bytes.Buffer
		cmd.Stdout = &stdout
		return runExit(t, cmd), stdout.Bytes()
	}
	wholeCode, wholeOut := run("whole", opt)
	// twice: scale 2 + 1 = 7, scale 7 + 1 = 22; count under inc: 6 + 7;
	// tally under double: 8 + 10.
	if wholeCode != 53 || string(wholeOut) != "53\n" {
		t.Fatalf("whole-program build exited %d printing %q, want 53 and \"53\\n\"", wholeCode, wholeOut)
	}
	sep := opt
	sep.Separate = true
	sepCode, sepOut := run("separate", sep)
	if sepCode != wholeCode || !bytes.Equal(sepOut, wholeOut) {
		t.Fatalf("separate build exited %d printing %q; whole-program %d printing %q", sepCode, sepOut, wholeCode, wholeOut)
	}

	obj, rep, err := Compile([]byte(separateLib), Options{Target: opt.Target, Emit: "obj", Solver: "kernel", Library: true, SourcePath: "util.hi"})
	if err != nil {
		t.Fatalf("library: %v (%v)", err, rep.Diagnostics)
	}
	f, err := elf.NewFile(bytes.NewReader(obj))
	if err != nil {
		t.Fatal(err)
	}
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	global := map[string]bool{}
	for _, s := range syms {
		if elf.ST_BIND(s.Info) == elf.STB_GLOBAL && s.Section != elf.SHN_UNDEF {
			global[s.Name] = true
		}
	}
	for name, want := range map[string]bool{
		"geom::util::scale": true, "geom::util::tally": true, "geom::util::report": true,
		"geom::util::twice": true, "geom::util::count": false,
	} {
		if global[name] != want {
			t.Errorf("library object exports %s: %t, want %t (globals %v)", name, global[name], want, global)
		}
	}
}

// seqLib is a separately compiled module of map- and fold-like
// higher-order functions over its own list type.
const seqLib = `module geom::seq where
  data Nums where
    Nil : Nums
    Cons : Int -> Nums -> Nums

  total fn mapAll (f : Int -> Int) (xs : Nums) : Nums = match xs with
    | Nil => Nil
    | Cons x r => Cons (f x) (mapAll f r)

  total fn foldAll (f : Int -> Int -> Int) (acc : Int) (xs : Nums) : Int = match xs with
    | Nil => acc
    | Cons x r => foldAll f (f acc x) r
`

// seqMain passes the library a capturing lambda, a top-level function and
// a two-argument lambda: ys = [15, 25, 35], zs = [30, 50, 70], and the
// fold 0·3 + 30 = 30, 30·3 + 50 = 140, 140·3 + 70 = 490.
const seqMain = `module app::main where
  import geom::seq

  total fn double (x : Int) : Int = x * 2

  fn main : Int ! {Io}
    = let k = 5 in
      let xs = geom::seq::Cons 1 (geom::seq::Cons 2 (geom::seq::Cons 3 geom::seq::Nil)) in
      let ys = geom::seq::mapAll (fn (y : Int) => y * 10 + k) xs in
      let zs = geom::seq::mapAll double ys in
      let s = geom::seq::foldAll (fn (a : Int) (b : Int) => a * 3 + b) 0 zs in
      let shown = println s in
      s - 400
`

// A separately compiled module exporting map- and fold-like higher-order
// functions runs its importer's closures through the closure ABI: the
// library object defines them (no importer instantiates them), and the
// separately linked program matches its whole-program build.
func TestSeparateHigherOrderExportMatchesWholeProgram(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("runs x86-64 Linux executables")
	}
	dir := t.TempDir()
	lib := filepath.Join(dir, "lib")
	if err := os.MkdirAll(filepath.Join(lib, "geom"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(lib, "geom", "seq.hi"), []byte(seqLib), 0o644); err != nil {
		t.Fatal(err)
	}
	opt := Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "kernel", ModulePath: []string{lib}, SourcePath: "main.hi"}
	run := func(name string, opt Options) (int, []byte) {
		out, rep, err := Compile([]byte(seqMain), opt)
		if err != nil {
			t.Fatalf("%s build: %v (%v)", name, err, rep.Diagnostics)
		}
		path := filepath.Join(dir, name)
		writeExecutable(t, path, out)
		cmd := exec.Command(path)
		var stdout bytes.Buffer
		cmd.Stdout = &stdout
		return runExit(t, cmd), stdout.Bytes()
	}
	wholeCode, wholeOut := run("whole", opt)
	if wholeCode != 90 || string(wholeOut) != "490\n" {
		t.Fatalf("whole-program build exited %d printing %q, want 90 and \"490\\n\"", wholeCode, wholeOut)
	}
	sep := opt
	sep.Separate = true
	sepCode, sepOut := run("separate", sep)
	if sepCode != wholeCode || !bytes.Equal(sepOut, wholeOut) {
		t.Fatalf("separate build exited %d printing %q; whole-program %d printing %q", sepCode, sepOut, wholeCode, wholeOut)
	}

	obj, rep, err := Compile([]byte(seqLib), Options{Target: opt.Target, Emit: "obj", Solver: "kernel", Library: true, SourcePath: "seq.hi"})
	if err != nil {
		t.Fatalf("library: %v (%v)", err, rep.Diagnostics)
	}
	f, err := elf.NewFile(bytes.NewReader(obj))
	if err != nil {
		t.Fatal(err)
	}
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	global := map[string]bool{}
	for _, s := range syms {
		if elf.ST_BIND(s.Info) == elf.STB_GLOBAL && s.Section != elf.SHN_UNDEF {
			global[s.Name] = true
		}
	}
	for _, name := range []string{"geom::seq::mapAll", "geom::seq::foldAll"} {
		if !global[name] {
			t.Errorf("library object does not export %s (globals %v)", name, global)
		}
	}
	// The program's object calls them: it instantiates neither.
	prog, rep, err := Compile([]byte(seqMain), Options{Target: opt.Target, Emit: "obj", Solver: "kernel", ModulePath: []string{lib}, Separate: true, SourcePath: "main.hi"})
	if err != nil {
		t.Fatalf("program object: %v (%v)", err, rep.Diagnostics)
	}
	pf, err := elf.NewFile(bytes.NewReader(prog))
	if err != nil {
		t.Fatal(err)
	}
	psyms, err := pf.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	undefined := map[string]bool{}
	for _, s := range psyms {
		if s.Section == elf.SHN_UNDEF {
			undefined[s.Name] = true
		}
	}
	for _, name := range []string{"geom::seq::mapAll", "geom::seq::foldAll"} {
		if !undefined[name] {
			t.Errorf("program object does not call %s from the library (undefined %v)", name, undefined)
		}
	}
}
