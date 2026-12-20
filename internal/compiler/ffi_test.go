package compiler

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"

	"hilang/internal/codegen"
)

// cObject compiles C source with the system's cc into an object for this
// machine; the test is skipped where no cc runs or executables of this
// machine cannot run (choices.md C21 links static, libc-free C code).
func cObject(t *testing.T, src string, flags ...string) codegen.Foreign {
	t.Helper()
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" {
		t.Skipf("C interop runs natively on x86_64 Linux only, not %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("no C compiler (cc) on PATH")
	}
	dir := t.TempDir()
	in, out := filepath.Join(dir, "lib.c"), filepath.Join(dir, "lib.o")
	if err := os.WriteFile(in, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	args := append([]string{"-c", "-O2", "-ffreestanding", "-fPIE", "-o", out, in}, flags...)
	if msg, err := exec.Command(cc, args...).CombinedOutput(); err != nil {
		t.Fatalf("cc: %v\n%s", err, msg)
	}
	data, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	return codegen.Foreign{Name: "lib.o", Data: data}
}

// runLinked compiles src linked with objs and runs it with args.
func runLinked(t *testing.T, src string, objs []codegen.Foreign, args ...string) (stdout, stderr string, code int) {
	t.Helper()
	out, rep, err := Compile([]byte(src), Options{Target: "x86_64-unknown-linux-gnu", TargetCPU: "x86-64", Emit: "elf", Solver: "z3", SourcePath: "ffi.hi", Link: objs})
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	path := filepath.Join(t.TempDir(), "prog")
	writeExecutable(t, path, out)
	cmd := exec.Command(path, args...)
	var o, e bytes.Buffer
	cmd.Stdout, cmd.Stderr = &o, &e
	if err := cmd.Run(); err != nil {
		var ee *exec.ExitError
		if !errors.As(err, &ee) {
			t.Fatal(err)
		}
		code = ee.ExitCode()
	}
	return o.String(), e.String(), code
}

const ffiC = `#include <stdarg.h>
#include <stdint.h>

struct pair { int32_t lo; double weight; };

int64_t c_add3(int64_t a, int32_t b, uint8_t c) { return a + b + c; }
double c_hyp2(double x, double y) { return x * x + y * y; }
struct pair c_scale(struct pair p, int64_t k) { p.lo *= (int32_t)k; p.weight *= (double)k; return p; }

static char *put_int(char *out, int64_t v) {
	char tmp[24]; int n = 0;
	uint64_t u = v < 0 ? -(uint64_t)v : (uint64_t)v;
	do { tmp[n++] = (char)('0' + u % 10); u /= 10; } while (u);
	if (v < 0) *out++ = '-';
	while (n) *out++ = tmp[--n];
	return out;
}

/* A printf-like formatter into buf: %d takes an int64_t, %% is a percent sign. */
int32_t c_format(char *buf, const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	char *out = buf;
	for (const char *p = fmt; *p; p++) {
		if (p[0] == '%' && p[1] == 'd') { out = put_int(out, va_arg(ap, int64_t)); p++; }
		else if (p[0] == '%' && p[1] == '%') { *out++ = '%'; p++; }
		else *out++ = *p;
	}
	*out = 0;
	va_end(ap);
	return (int32_t)(out - buf);
}

extern int64_t hl_triple(int64_t);
int64_t c_via_export(int64_t x) { return hl_triple(x) + 1; }

int64_t c_apply_twice(int64_t (*f)(int64_t), int64_t x) { return f(f(x)); }

int64_t c_negate(int64_t x) { return -x; }
`

const ffiHead = `module t::ffi_e2e where
  import std::ffi

  structure Pair where
    lo : {v : Int | -2147483648 ≤ v ∧ v < 2147483648}
    weight : Float

  @[extern("c", "c_add3")]
  fn add3 (a : Int) (b : {v : Int | -2147483648 ≤ v ∧ v < 2147483648}) (c : {v : Int | 0 ≤ v ∧ v < 256}) : Int ! {ffi}

  @[extern("c", "c_hyp2")]
  fn hyp2 (x : Float) (y : Float) : Float ! {ffi}

  @[extern("c", "c_scale")]
  fn scalePair (p : Pair) (k : Int) : Pair ! {ffi}

  @[extern("c", "c_format"), variadic(2)]
  fn format2 (buf : Array Int) (fmt : String) (a : Int) (b : Int) : {v : Int | -2147483648 ≤ v ∧ v < 2147483648} ! {ffi}

  @[extern("c", "c_via_export")]
  fn viaExport (x : Int) : Int ! {ffi}

  @[extern("c", "c_apply_twice")]
  fn applyTwice (f : Int) (x : Int) : Int ! {ffi}

  @[extern("c", "c_negate")]
  fn negateNat (x : Int) : Nat ! {ffi}

  @[export("c", "hl_triple")]
  total fn triple (x : Int) : Int = 3 * x

  total fn inc (x : Int) : Int = x + 1

`

// C functions called with ints (narrow ones extended), doubles, a struct
// by value in and out, a variadic formatter writing into a std::ffi
// buffer, C calling an exported HILANG function, and a C callback made
// by c_function.
func TestFFICLinkCalls(t *testing.T) {
	t.Parallel()
	obj := cObject(t, ffiC, "-fstack-protector-all")
	src := ffiHead + `  fn main : () ! {ffi, Io, alloc} =
    let u1 = println (add3 1000000000000 (0 - 5) 200) in
    let u2 = println (if hyp2 3.0 4.0 = 25.0 then 1 else 0) in
    let p = scalePair (Pair.mk 21 1.5) 2 in
    let u3 = println (p.lo + 0) in
    let u4 = println (if p.weight = 3.0 then 1 else 0) in
    let buf = std::ffi::byteBuffer 64 in
    let n = format2 buf "%d + %d%%" 40 (0 - 2) in
    let u5 = println (n + 0) in
    let u6 = println (std::ffi::cString buf) in
    let u7 = println (viaExport 14) in
    println (applyTwice (c_function inc) 40)
`
	stdout, stderr, code := runLinked(t, src, []codegen.Foreign{obj})
	want := "1000000000195\n1\n42\n1\n8\n40 + -2%\n43\n42\n"
	if code != 0 || stdout != want || stderr != "" {
		t.Errorf("exit %d, stdout %q, stderr %q; want 0, %q", code, stdout, stderr, want)
	}
}

// A foreign function declared to return a Nat that returns a negative
// value stops the program with exit status 80 (choices.md C2).
func TestFFICLinkNegativeNat(t *testing.T) {
	t.Parallel()
	obj := cObject(t, ffiC)
	src := ffiHead + `  fn main : () ! {ffi, Io} = println (negateNat 5 + 0)
`
	if _, _, code := runLinked(t, src, []codegen.Foreign{obj}); code != 80 {
		t.Errorf("exit %d, want 80", code)
	}
}

// Linked C code's stack protector reads the canary the startup object
// seeded; an overwritten one ends in __stack_chk_fail, exit status 81.
func TestFFICLinkStackProtector(t *testing.T) {
	t.Parallel()
	obj := cObject(t, `#include <stdint.h>
int64_t c_smash(int64_t n) {
	volatile char buf[8];
	for (int64_t i = 0; i < n; i++) buf[i] = (char)i;
	return buf[0];
}
`, "-fstack-protector-all", "-O0")
	src := `module t::ffi_smash where
  @[extern("c", "c_smash")]
  fn smash (n : Int) : Int ! {ffi}

  fn main (n : Int) : () ! {ffi, Io} = println (smash n)
`
	if stdout, stderr, code := runLinked(t, src, []codegen.Foreign{obj}, "4"); code != 0 || stdout != "0\n" || stderr != "" {
		t.Errorf("within bounds: exit %d, stdout %q, stderr %q; want 0, %q", code, stdout, stderr, "0\n")
	}
	// No HILANG code runs after the canary is found overwritten, so
	// buffered output is not written either.
	stdout, stderr, code := runLinked(t, src, []codegen.Foreign{obj}, "64")
	if code != 81 || stdout != "" || stderr != "*** stack smashing detected ***\n" {
		t.Errorf("overflow: exit %d, stdout %q, stderr %q; want 81 and the message", code, stdout, stderr)
	}
}

// A closure passed for a callback parameter reaches C as a function
// pointer and its environment; C calls it twice.
func TestFFICLinkClosureCallback(t *testing.T) {
	t.Parallel()
	obj := cObject(t, `#include <stdint.h>
int64_t c_call_env(int64_t (*f)(int64_t, void *), void *env, int64_t x) { return f(f(x, env), env); }
`)
	src := `module t::ffi_cb where
  @[extern("c", "c_call_env")]
  fn callEnv (f : Int -> Int) (x : Int) : Int ! {ffi}

  fn main (k : Int) : () ! {ffi, Io} = println (callEnv (fn (y : Int) => y * k + 1) 5)
`
	if stdout, stderr, code := runLinked(t, src, []codegen.Foreign{obj}, "3"); code != 0 || stdout != "49\n" || stderr != "" {
		t.Errorf("exit %d, stdout %q, stderr %q; want 0, %q", code, stdout, stderr, "49\n")
	}
}

// Spawned threads call C (spawn accepts a function whose row is {ffi},
// and still a pure one): each thread has its own `__thread` counter, so
// the two threads count 5+5 and 7+7 apart, and the main thread's
// counter starts from 0 after both.
func TestFFICLinkSpawnedThreadLocal(t *testing.T) {
	t.Parallel()
	obj := cObject(t, `#include <stdint.h>
__thread int64_t acc;
int64_t c_bump(int64_t n) { acc += n; return acc; }
`)
	src := `module t::ffi_thr where
  @[extern("c", "c_bump")]
  fn bump (x : Int) : Int ! {ffi}

  fn work (x : Int) : Int ! {ffi} = let a = bump x in bump x

  fn pure1 (x : Int) : Int = x + 1

  fn main : () ! {ffi, Io, par} =
    let t1 = spawn work 5 in
    let t2 = spawn work 7 in
    let a = join t1 in
    let b = join t2 in
    let u = println (a + 0) in
    let v = println (b + 0) in
    let w = println (join (spawn pure1 1)) in
    println (bump 1)
`
	if stdout, stderr, code := runLinked(t, src, []codegen.Foreign{obj}); code != 0 || stdout != "10\n14\n2\n1\n" || stderr != "" {
		t.Errorf("exit %d, stdout %q, stderr %q; want 0, %q", code, stdout, stderr, "10\n14\n2\n1\n")
	}
}
