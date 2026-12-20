package toolkit

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// repl runs hirepl on script and returns its output and exit code.
func repl(t *testing.T, script string) (string, int) {
	t.Helper()
	cmd, ok := Lookup("hirepl")
	if !ok {
		t.Fatal("hirepl is not registered")
	}
	flags, err := ParseFlags(append(commonOptions(), cmd.Options...), nil)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	ctx := &Context{Tool: "hirepl", Flags: flags, Stdin: strings.NewReader(script), Stdout: &out, Stderr: io.Discard, Dir: t.TempDir()}
	code, err := invoke(cmd, ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range ctx.Diagnostics {
		t.Errorf("diagnostic: %+v", d)
	}
	return out.String(), code
}

func TestReplDeclaresAndPrintsValuesOfAnyType(t *testing.T) {
	out, code := repl(t, strings.Join([]string{
		"total fn sq (x : Int) : Int = x * x",
		"sq 7",
		"\"hi\"",
		"sq 2 = 4",
		"Cons 1 (Cons (sq 2) Nil)",
		"Some (sq 3)",
		":type sq 2",
		":{",
		"total fn twice (x : Int) : Int",
		"  = sq x + sq x",
		":}",
		"twice 3",
		"let u = print_string \"side effect\\n\" in u",
		"total fn sq (y : Int) : Int = y",
		"sq true",
		":reset",
		"sq 1",
		"total fn sq (y : Int) : Int = y + 1",
		"sq 1",
		":quit",
		"sq 2",
	}, "\n"))
	want := strings.Join([]string{
		"sq : (ω x:Int) -> Int",
		"49",
		"hi",
		"true",
		"[1, 4]",
		"error: a value of type std::option::Option<Int> cannot be printed: no instance of std::io::Display<std::option::Option<Int>> (an instance of Display std::option::Option<Int> prints it)",
		"sq 2 : Int",
		"twice : (ω x:Int) -> Int",
		"18",
		"side effect",
		"12",
		"error: sq is already defined in this session (:reset forgets the session)",
		"error: 1:4: expected Int but found Bool",
		"error: 1:1: unbound name sq",
		"sq : (ω y:Int) -> Int",
		"2",
	}, "\n") + "\n"
	if out != want {
		t.Fatalf("session output:\n%s\nwant:\n%s", out, want)
	}
	if code != ExitError {
		t.Fatalf("exit code %d, want %d for a session with errors", code, ExitError)
	}
}

// The session's environment is the chain of checked modules: a new input
// elaborates only itself, so the source of an earlier module is not read
// again once a later one imports it.
func TestReplElaboratesOnlyTheNewInput(t *testing.T) {
	r, err := newReplSession(CompilerOptions(newFlags(nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := r.close(); err != nil {
			t.Fatal(err)
		}
	}()
	if _, err := r.declare("total fn sq (x : Int) : Int = x * x"); err != nil {
		t.Fatal(err)
	}
	if _, err := r.declare("total fn quad (x : Int) : Int = sq (sq x)"); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(r.dir, "repl", "c1.hi")); err != nil {
		t.Fatal(err)
	}
	if _, err := r.declare("total fn oct (x : Int) : Int = quad (sq x)"); err != nil {
		t.Fatal(err)
	}
	if out, err := r.eval("oct 2 + sq 1"); err != nil || out != "257" {
		t.Fatalf("oct 2 + sq 1 = %q, %v", out, err)
	}
}
