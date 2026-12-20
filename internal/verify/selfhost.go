package verify

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	"hilang/internal/compiler"
	"hilang/internal/hash"
	"hilang/internal/syntax"
)

// Stage hi1 of the bootstrap chain (specification §10 Phase 14) is the
// front end written in HILANG: testdata/bootstrap/hi1 normalizes, lexes
// and parses a source file as internal/syntax does. `hi1 file.hi` writes
// syntax.Encode of the file's concrete syntax tree, or encoding/json of
// its syntax errors with exit status 1. The differential below holds it
// to the Go front end byte for byte.
const (
	// FrontEndSource is stage hi1's entry module, relative to the tree.
	FrontEndSource = "testdata/bootstrap/hi1/main.hi"
	// FrontEndModulePath is the directory stage hi1's modules
	// (bootstrap::hi1::…) are imported from, relative to the tree.
	FrontEndModulePath = "testdata"
)

// FrontEndOutput is what stage hi1 must write for the source bytes src
// and its exit status: syntax.Encode of the parse, or the JSON array of
// the syntax errors (exit 1).
func FrontEndOutput(src []byte) ([]byte, int, error) {
	f, err := syntax.Parse(src, hash.Bytes(src))
	if err != nil {
		errs := syntax.Errors(err)
		if errs == nil {
			return nil, 0, err
		}
		out, err := json.Marshal(errs)
		return out, 1, err
	}
	out, err := syntax.Encode(f)
	return out, 0, err
}

// FrontEndCorpus lists the HILANG sources of the tree at root, relative
// to it and sorted: every .hi file under testdata and std.
func FrontEndCorpus(root string) ([]string, error) {
	var files []string
	for _, dir := range []string{"testdata", "std"} {
		err := filepath.WalkDir(filepath.Join(root, dir), func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() && strings.HasSuffix(path, ".hi") {
				rel, err := filepath.Rel(root, path)
				if err != nil {
					return err
				}
				files = append(files, filepath.ToSlash(rel))
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	slices.Sort(files)
	return files, nil
}

// BuildFrontEnd compiles stage hi1 of the tree at root with this
// toolchain into an executable for this machine at out (FrontEndBuild).
func BuildFrontEnd(root, out string) error {
	src, err := os.ReadFile(filepath.Join(root, FrontEndSource))
	if err != nil {
		return err
	}
	elf, rep, err := compiler.Compile(src, compiler.Options{
		Emit: FrontEndBuild.Emit, Solver: FrontEndBuild.Solver,
		ModulePath: []string{filepath.Join(root, FrontEndModulePath)},
		SourcePath: filepath.Join(root, FrontEndSource),
	})
	if err != nil {
		return fmt.Errorf("compiling %s: %w (%v)", FrontEndSource, err, rep.Diagnostics)
	}
	return writeExecutable(out, elf)
}

// writeExecutable writes an executable that a concurrent fork cannot
// hold open for writing (which would make running it fail with
// ETXTBSY).
func writeExecutable(path string, data []byte) error {
	syscall.ForkLock.RLock()
	defer syscall.ForkLock.RUnlock()
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC|syscall.O_CLOEXEC, 0o755)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// FrontEndReport measures one differential run of stage hi1.
type FrontEndReport struct {
	// Files is the number of sources compared; Rejected of them have
	// lexical or syntax errors (hi1 reports the errors).
	Files    int `json:"files"`
	Rejected int `json:"rejected"`
	// SourceBytes and OutputBytes total the sources read and the
	// outputs compared.
	SourceBytes int64 `json:"sourceBytes"`
	OutputBytes int64 `json:"outputBytes"`
	// Wall is the elapsed time of the hi1 runs (Workers at once); CPU
	// their user and system time.
	Wall    time.Duration `json:"wall"`
	CPU     time.Duration `json:"cpu"`
	Workers int           `json:"workers"`
	// Slowest is the source whose run took the most user and system
	// time, SlowestCPU that time.
	Slowest    string        `json:"slowest"`
	SlowestCPU time.Duration `json:"slowestCpu"`
}

func (r FrontEndReport) String() string {
	perFile := time.Duration(0)
	if r.Files > 0 {
		perFile = r.CPU / time.Duration(r.Files)
	}
	return fmt.Sprintf("%d sources (%d rejected), %d bytes in, %d bytes out: %v wall with %d workers, %v CPU (%v per source; slowest %s, %v)",
		r.Files, r.Rejected, r.SourceBytes, r.OutputBytes, r.Wall.Round(time.Millisecond), r.Workers,
		r.CPU.Round(time.Millisecond), perFile.Round(time.Microsecond), r.Slowest, r.SlowestCPU.Round(time.Millisecond))
}

// frontEndTimeout bounds one run of hi1 on one source.
const frontEndTimeout = 2 * time.Minute

// FrontEndDifferential runs the hi1 executable bin on every file
// (relative to root) and compares its output and exit status with
// FrontEndOutput's. Any difference is an error naming the file and the
// first differing byte.
func FrontEndDifferential(bin, root string, files []string) (FrontEndReport, error) {
	rep := FrontEndReport{Files: len(files), Workers: min(runtime.NumCPU(), 8)}
	type result struct {
		rejected bool
		src, out int64
		cpu      time.Duration
		err      error
	}
	results := make([]result, len(files))
	work := make(chan int)
	var wg sync.WaitGroup
	start := time.Now()
	for range rep.Workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range work {
				r := &results[i]
				path := filepath.Join(root, files[i])
				src, err := os.ReadFile(path)
				if err != nil {
					r.err = err
					continue
				}
				want, wantCode, err := FrontEndOutput(src)
				if err != nil {
					r.err = fmt.Errorf("%s: Go front end: %w", files[i], err)
					continue
				}
				ctx, cancel := context.WithTimeout(context.Background(), frontEndTimeout)
				cmd := exec.CommandContext(ctx, bin, path)
				var stdout, stderr bytes.Buffer
				cmd.Stdout, cmd.Stderr = &stdout, &stderr
				runErr := cmd.Run()
				cancel()
				code := 0
				if runErr != nil {
					var ee *exec.ExitError
					if !errors.As(runErr, &ee) || !ee.Exited() {
						r.err = fmt.Errorf("%s: hi1: %w: %s", files[i], runErr, strings.TrimSpace(stderr.String()))
						continue
					}
					code = ee.ExitCode()
				}
				if cmd.ProcessState != nil {
					r.cpu = cmd.ProcessState.UserTime() + cmd.ProcessState.SystemTime()
				}
				got := stdout.Bytes()
				if code != wantCode || !bytes.Equal(got, want) {
					r.err = fmt.Errorf("%s: hi1 exits %d, Go front end %d; %s", files[i], code, wantCode, firstDifference(got, want))
					continue
				}
				r.rejected, r.src, r.out = wantCode != 0, int64(len(src)), int64(len(got))
			}
		}()
	}
	for i := range files {
		work <- i
	}
	close(work)
	wg.Wait()
	rep.Wall = time.Since(start)
	var errs []error
	for i, r := range results {
		if r.err != nil {
			errs = append(errs, r.err)
			continue
		}
		if r.rejected {
			rep.Rejected++
		}
		rep.SourceBytes += r.src
		rep.OutputBytes += r.out
		rep.CPU += r.cpu
		if r.cpu > rep.SlowestCPU {
			rep.Slowest, rep.SlowestCPU = files[i], r.cpu
		}
	}
	return rep, errors.Join(errs...)
}

// frontEndErrorInputs are sources the Go front end rejects, one for each
// way normalization, the lexer, the layout pass and the parser fail.
var frontEndErrorInputs = map[string]string{
	"invalid_utf8.hi":          "module a where\n  fn f : Int = \xff\n",
	"truncated_utf8.hi":        "module a where\n  fn s : String = \"\xe2\x82\"\n",
	"overlong_utf8.hi":         "module a where\n  fn s : String = \"\xc0\xaf\"\n",
	"surrogate_utf8.hi":        "module a where\n  fn s : String = \"\xed\xa0\x80\"\n",
	"utf8_at_end.hi":           "module a where\n  fn f : Int = 1\n\xf0\x9f",
	"bad_escape.hi":            "module a where\n  fn s : String = \"a\\qb\"\n",
	"bad_char_escape.hi":       "module a where\n  fn c : Char = '\\z'\n",
	"unterminated_escape.hi":   "module a where\n  fn s : String = \"abc\\",
	"incomplete_u_escape.hi":   "module a where\n  fn s : String = \"\\u12\"\n",
	"invalid_u_escape.hi":      "module a where\n  fn s : String = \"\\uZZZZ\"\n",
	"unterminated_string.hi":   "module a where\n  fn s : String = \"abc\n  fn t : Int = 1\n",
	"unterminated_char.hi":     "module a where\n  fn c : Char = 'a\n",
	"unterminated_comment.hi":  "module a where\n  /* open\n  fn f : Int = 1\n",
	"two_char_literal.hi":      "module a where\n  fn c : Char = 'ab'\n",
	"unexpected_char.hi":       "module a where\n  fn f : Int = 1 ` 2\n",
	"nul_byte.hi":              "module a where\n  fn f : Int = 1\x00\n",
	"no_indented_block.hi":     "module a where\n  data T where\n  fn f : Int = 1\n",
	"unmatched_close.hi":       "module a where\n  fn f : Int = 1)\n",
	"mismatched_close.hi":      "module a where\n  fn f : Int = (1 + 2]\n",
	"unclosed_open.hi":         "module a where\n  fn f : Int = [1, (2\n",
	"dangling_operator.hi":     "module a where\n  fn f : Int = 1 +\n",
	"keyword_as_name.hi":       "module a where\n  fn match : Int = 1\n",
	"unclosed_binder.hi":       "module a where\n  fn f (x : Int : Int = x\n",
	"let_without_body.hi":      "module a where\n  fn f : Int = let x = 1 in\n",
	"if_without_else.hi":       "module a where\n  fn f : Int = if 1 then 2\n",
	"empty_op_clause.hi":       "module a where\n  handler h : E where\n    op\n",
	"bare_module.hi":           "module\n",
	"bad_type.hi":              "module a where\n  fn f : -> = 1\n",
	"bad_match.hi":             "module a where\n  fn f (x : Int) : Int = match x with | => 1\n",
	"bad_data.hi":              "module a where\n  data T where\n    : Int -> T\n",
	"crlf_error.hi":            "module a where\r\n  fn f : Int = (1\r\n",
	"non_nfc_then_escape.hi":   "module a where\n  fn s : String = \"e\u0301\\q\"\n",
	"non_nfc_identifier.hi":    "module a where\n  fn cafe\u0301 : Int = (\n",
	"several_errors.hi":        "module a where\n  fn f : Int = (1\n  fn g : String = \"\\q\"\n  fn h : Int = ]\n",
	"error_after_bom.hi":       "\ufeffmodule a where\n  fn f : Int = )\n",
	"deep_unclosed.hi":         "module a where\n  fn f : Int = ((((((((((((((((1\n",
	"bad_attribute.hi":         "module a where\n  @[\n  fn f : Int = 1\n",
	"bad_contract.hi":          "module a where\n  fn f (x : Int) : Int\n    requires\n    = x\n",
	"empty_where_effect.hi":    "module a where\n  effect E {\n",
	"stray_operator.hi":        "module a where\n  fn f : Int = * 2\n",
	"unicode_unexpected.hi":    "module a where\n  fn f : Int = 1 § 2\n",
	"string_newline_escape.hi": "module a where\n  fn s : String = \"\\\n\"\n",
}

// frontEndPrefixSources are sources every prefix of which (at a stride)
// stage hi1 must handle as the Go front end does: cut anywhere, a module
// ends inside tokens, layout blocks and delimiters.
var frontEndPrefixSources = []string{"testdata/answer.hi", "std/eq.hi", "testdata/bootstrap/hi1/main.hi"}

// FrontEndSuite is one input set of the stage hi1 differential: Files,
// relative to Root.
type FrontEndSuite struct {
	Name, Root string
	Files      []string
}

// FrontEndSuites are the input sets stage hi1 is held to: "corpus", every
// source of the tree at root; "errors", frontEndErrorInputs, each of
// which the Go front end must reject; and "prefixes", truncations of
// frontEndPrefixSources at a stride. The last two are written under dir.
func FrontEndSuites(root, dir string) ([]FrontEndSuite, error) {
	corpus, err := FrontEndCorpus(root)
	if err != nil {
		return nil, err
	}
	errDir, prefixDir := filepath.Join(dir, "errors"), filepath.Join(dir, "prefixes")
	for _, d := range []string{errDir, prefixDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return nil, err
		}
	}
	var errs []string
	for _, name := range slices.Sorted(maps.Keys(frontEndErrorInputs)) {
		src := []byte(frontEndErrorInputs[name])
		if _, code, err := FrontEndOutput(src); err != nil || code != 1 {
			return nil, fmt.Errorf("error input %s: the Go front end does not reject it (exit %d, %v)", name, code, err)
		}
		if err := os.WriteFile(filepath.Join(errDir, name), src, 0o644); err != nil {
			return nil, err
		}
		errs = append(errs, name)
	}
	var prefixes []string
	for _, rel := range frontEndPrefixSources {
		src, err := os.ReadFile(filepath.Join(root, rel))
		if err != nil {
			return nil, err
		}
		stride := max(len(src)/97, 1)
		for n := 0; n < len(src); n += stride {
			name := fmt.Sprintf("%s.%d.hi", filepath.Base(rel), n)
			if err := os.WriteFile(filepath.Join(prefixDir, name), src[:n], 0o644); err != nil {
				return nil, err
			}
			prefixes = append(prefixes, name)
		}
	}
	return []FrontEndSuite{{"corpus", root, corpus}, {"errors", errDir, errs}, {"prefixes", prefixDir, prefixes}}, nil
}

// firstDifference describes where got first departs from want.
func firstDifference(got, want []byte) string {
	i := 0
	for i < len(got) && i < len(want) && got[i] == want[i] {
		i++
	}
	if i == len(got) && i == len(want) {
		return "same output"
	}
	excerpt := func(b []byte) string {
		lo, hi := max(i-40, 0), min(i+40, len(b))
		return fmt.Sprintf("%q", b[lo:hi])
	}
	return fmt.Sprintf("outputs differ at byte %d of %d (Go %d): hi1 %s, Go %s", i, len(got), len(want), excerpt(got), excerpt(want))
}
