package compiler

import (
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/hash"
)

// unhandledUserEffects lists the labels of the entry's elaborated effect
// row that name an effect the program declares: no handler can surround
// the entry, so native code generation must reject them.
func unhandledUserEffects(t *testing.T, src []byte) []string {
	t.Helper()
	cfg, err := normalizeOptions(Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err != nil {
		t.Fatal(err)
	}
	m, err := core.ElaborateModule(src, hash.Bytes(src), cfg.resolver(nil))
	if err != nil {
		t.Fatalf("elaborate: %v", err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	entry := backend.EntryOf(md)
	if entry == nil {
		t.Fatal("no entry")
	}
	// A row label is an effect or one of its operations (`E.op`). An operation
	// performed on a session endpoint is a channel operation, not a
	// handled one.
	declared := map[string]bool{}
	session := map[string]bool{}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind == "effect" && !d.HasAttr("native") {
			declared[d.Name] = true // a native effect's default handler is the target's
		}
		walkTerm(d.Body, func(x *core.Term) {
			if x.Kind == core.KPerform && len(x.Args) > 0 && x.Args[0].Type != nil && x.Args[0].Type.Kind == core.KSess {
				session[x.Name] = true
			}
		})
	}
	var out []string
	for _, label := range entry.Effect.Labels {
		name, _, _ := strings.Cut(label, "<")
		if (declared[name] || declared[core.OperationEffect(label)]) && !session[label] {
			out = append(out, label)
		}
	}
	return out
}

// sortedLines is out's lines (each with its newline) in sorted order.
func sortedLines(out []byte) []byte {
	lines := slices.Collect(strings.Lines(string(out)))
	slices.Sort(lines)
	return []byte(strings.Join(lines, ""))
}

func walkTerm(t *core.Term, f func(*core.Term)) {
	if t == nil {
		return
	}
	f(t)
	for _, a := range t.Args {
		walkTerm(a, f)
	}
	for _, c := range t.Cases {
		walkTerm(c.Body, f)
	}
}

// Every testdata program's native entry is decided by its elaborated
// effect row: an entry whose row names a user effect is rejected with
// E.UNHANDLED (a native effect's default handler is the target's); a
// reject fixture (an `// expect-error: <code> …` line, verify's reject
// suite) with its declared code; any other compiles (choices.md C18
// picks an entry the ABI accepts), and its executable, run with the
// argument 5, exits like the backend's reference interpreter running the
// unoptimized program, with the same output (with threads, the same
// lines, in the order of some schedule). The reference run has 2^26
// steps unless the fixture declares its budget (`// interpret-fuel:
// <steps>`).
func TestTestdataNativeEntries(t *testing.T) {
	t.Parallel()
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	paths, err := filepath.Glob("../../testdata/*.hi")
	if err != nil {
		t.Fatal(err)
	}
	more, err := filepath.Glob("../../testdata/bootstrap/*.hi")
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range append(paths, more...) {
		t.Run(strings.TrimPrefix(path, "../../testdata/"), func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			unhandled := unhandledUserEffects(t, src)
			var rejectCode string
			// The reference run's step budget: a fixture that needs more
			// than the default declares its budget (the interpreter is
			// deterministic, so its step count is the fixture's).
			fuel := 1 << 26
			for line := range strings.Lines(string(src)) {
				line = strings.TrimSpace(line)
				if rest, ok := strings.CutPrefix(line, "// expect-error:"); ok {
					rejectCode, _, _ = strings.Cut(strings.TrimSpace(rest), " ")
				}
				if rest, ok := strings.CutPrefix(line, "// interpret-fuel:"); ok {
					steps, _, _ := strings.Cut(strings.TrimSpace(rest), " ")
					if fuel, err = strconv.Atoi(steps); err != nil {
						t.Fatalf("interpret-fuel: %v", err)
					}
				}
			}
			opts := Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3", SourcePath: path}
			out, rep, err := Compile(src, opts)
			if len(unhandled) > 0 {
				if err == nil || !strings.HasPrefix(err.Error(), "E.UNHANDLED: ") {
					t.Fatalf("entry row names %v, which nothing handles, but native compilation gave %v", unhandled, err)
				}
				return
			}
			if rejectCode != "" {
				if err == nil || !strings.HasPrefix(err.Error(), rejectCode+": ") {
					t.Fatalf("declared rejected with %s, but native compilation gave %v", rejectCode, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("compile: %v (%v)", err, rep.Diagnostics)
			}
			bin := filepath.Join(t.TempDir(), "prog")
			writeExecutable(t, bin, out)
			ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
			defer cancel()
			cmd := exec.CommandContext(ctx, bin, "5")
			var stdout bytes.Buffer
			cmd.Stdout = &stdout
			exit := 0
			if err := cmd.Run(); err != nil {
				var ee *exec.ExitError
				if !errors.As(err, &ee) || !ee.Exited() {
					t.Fatalf("native run: %v", err)
				}
				exit = ee.ExitCode()
			}
			want, rep, err := Interpret(src, opts, []uint64{5}, fuel, nil)
			if err != nil {
				t.Fatalf("interpreter: %v (%v)", err, rep.Diagnostics)
			}
			got, ref := stdout.Bytes(), want.Stdout
			if want.Spawned > 0 {
				// The interpreter's output is one schedule's; native
				// threads interleave their writes otherwise. The fixtures'
				// threads write whole lines, so each line arrives whole and
				// the outputs agree as multisets of lines.
				got, ref = sortedLines(got), sortedLines(ref)
			}
			if want.Trapped || uint64(exit) != want.Exit&0xff || !slices.Equal(got, ref) {
				t.Fatalf("native exit %d, stdout %q; interpreter %+v, stdout %q", exit, stdout.Bytes(), want, want.Stdout)
			}
		})
	}
}
