package verify

import (
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/compiler"
)

// ExpectPrefix starts the comment line by which a reject fixture declares
// the diagnostic the compiler must reject it with:
//
//	// expect-error: E.PASS kernel-code=domain-rt line=6
//	// expect-error: E.PASS message="pass cps-convert: entry main performs log"
//
// The first field is the diagnostic code. kernel-code is the diagnostic's
// kernel or domain code (its kernel-code fact) and line the 1-based line it
// is reported at: omitting either declares that the diagnostic has none.
// message, when given, must occur in the diagnostic's message.
const ExpectPrefix = "// expect-error:"

// Expectation is the diagnostic a reject fixture declares.
type Expectation struct {
	Code       string
	KernelCode string
	Line       int
	Message    string
}

func (e Expectation) String() string {
	s := e.Code
	if e.KernelCode != "" {
		s += " kernel-code=" + e.KernelCode
	}
	if e.Line != 0 {
		s += " line=" + strconv.Itoa(e.Line)
	}
	if e.Message != "" {
		s += " message=" + strconv.Quote(e.Message)
	}
	return s
}

// DeclaresRejection reports whether src has an expect-error line: it is
// then a reject fixture wherever it lives, and the test harness asserts
// the rejection it declares instead of running it as a program.
func DeclaresRejection(src []byte) bool {
	for line := range strings.Lines(string(src)) {
		if strings.HasPrefix(strings.TrimSpace(line), ExpectPrefix) {
			return true
		}
	}
	return false
}

// ParseExpectation reads the one expect-error line of src.
func ParseExpectation(src []byte) (Expectation, error) {
	var e Expectation
	found := false
	for i, line := range strings.Split(string(src), "\n") {
		rest, ok := strings.CutPrefix(strings.TrimSpace(line), ExpectPrefix)
		if !ok {
			continue
		}
		if found {
			return Expectation{}, fmt.Errorf("line %d: a second %q line", i+1, ExpectPrefix)
		}
		found = true
		var err error
		if e, err = parseExpectFields(rest); err != nil {
			return Expectation{}, fmt.Errorf("line %d: %w", i+1, err)
		}
	}
	if !found {
		return Expectation{}, fmt.Errorf("no %q line declares the expected diagnostic", ExpectPrefix)
	}
	return e, nil
}

func parseExpectFields(s string) (Expectation, error) {
	var e Expectation
	s = strings.TrimSpace(s)
	e.Code, s, _ = strings.Cut(s, " ")
	if !strings.HasPrefix(e.Code, "E.") {
		return e, fmt.Errorf("the first field %q is not a diagnostic code (E.…)", e.Code)
	}
	seen := map[string]bool{}
	for s = strings.TrimSpace(s); s != ""; s = strings.TrimSpace(s) {
		key, rest, ok := strings.Cut(s, "=")
		if !ok || strings.ContainsAny(key, " \t") {
			return e, fmt.Errorf("field %q is not key=value", s)
		}
		if seen[key] {
			return e, fmt.Errorf("field %s given twice", key)
		}
		seen[key] = true
		var value string
		if strings.HasPrefix(rest, `"`) {
			q, err := strconv.QuotedPrefix(rest)
			if err != nil {
				return e, fmt.Errorf("field %s: %w", key, err)
			}
			value, _ = strconv.Unquote(q)
			s = rest[len(q):]
		} else {
			value, s, _ = strings.Cut(rest, " ")
		}
		if value == "" {
			return e, fmt.Errorf("field %s is empty", key)
		}
		switch key {
		case "kernel-code":
			e.KernelCode = value
		case "line":
			n, err := strconv.Atoi(value)
			if err != nil || n < 1 {
				return e, fmt.Errorf("line %q is not a line number", value)
			}
			e.Line = n
		case "message":
			e.Message = value
		default:
			return e, fmt.Errorf("unknown field %s (want kernel-code, line or message)", key)
		}
	}
	return e, nil
}

// wireDiagnostic is a compiler report's JSON diagnostic line.
type wireDiagnostic struct {
	Severity, Code, Message string
	Span                    struct {
		File      string
		Line, Col int
	}
	Facts []struct{ Kind, Value string }
}

func (d wireDiagnostic) fact(kind string) string {
	for _, f := range d.Facts {
		if f.Kind == kind {
			return f.Value
		}
	}
	return ""
}

func (d wireDiagnostic) String() string {
	s := d.Code + ": " + d.Message
	if d.Span.File != "" {
		s = fmt.Sprintf("%s:%d:%d: %s", d.Span.File, d.Span.Line, d.Span.Col, s)
	}
	return s
}

// firstErrorDiagnostic is the first error of a compiler report.
func firstErrorDiagnostic(diags []string) (wireDiagnostic, bool) {
	for _, line := range diags {
		var d wireDiagnostic
		if json.Unmarshal([]byte(line), &d) == nil && d.Severity == "error" {
			return d, true
		}
	}
	return wireDiagnostic{}, false
}

// Check reports how the first error of diags differs from e.
func (e Expectation) Check(diags []string) error {
	d, ok := firstErrorDiagnostic(diags)
	if !ok {
		return errors.New("the report has no error diagnostic")
	}
	var diff []string
	if d.Code != e.Code {
		diff = append(diff, fmt.Sprintf("code %s, want %s", d.Code, e.Code))
	}
	if kc := d.fact("kernel-code"); kc != e.KernelCode {
		diff = append(diff, fmt.Sprintf("kernel-code %q, want %q", kc, e.KernelCode))
	}
	if d.Span.Line != e.Line {
		diff = append(diff, fmt.Sprintf("line %d, want %d", d.Span.Line, e.Line))
	}
	if e.Message != "" && !strings.Contains(d.Message, e.Message) {
		diff = append(diff, fmt.Sprintf("the message does not contain %q", e.Message))
	}
	if len(diff) > 0 {
		return fmt.Errorf("%s: %s", strings.Join(diff, "; "), d)
	}
	return nil
}

// rejection compiles the reject fixture src (--emit=check) and requires
// the rejection its expect-error line declares; detail is the diagnostic.
func rejection(path string, src []byte, opt compiler.Options) (Expectation, string, error) {
	want, err := ParseExpectation(src)
	if err != nil {
		return want, "", err
	}
	opt.Emit, opt.SourcePath = "check", path
	_, rep, cerr := compiler.Compile(src, opt)
	if cerr == nil {
		return want, "", fmt.Errorf("accepted; want %s", want)
	}
	if err := want.Check(rep.Diagnostics); err != nil {
		return want, "", fmt.Errorf("rejected for another reason: %w", err)
	}
	return want, firstError(rep.Diagnostics), nil
}

// Reject is the reject-suite case of the fixture src read from path: it
// passes only when the compiler rejects it with the diagnostic its
// expect-error line declares.
func Reject(path string, src []byte, opt compiler.Options) Case {
	c := Case{Name: path, Mode: "reject", Status: "pass"}
	_, detail, err := rejection(path, src, opt)
	if err != nil {
		c.Status, c.Detail = "fail", err.Error()
		return c
	}
	c.Detail = detail
	return c
}

// RejectSuite runs Reject on every fixture, GOMAXPROCS at a time; the
// cases are in the fixtures' order.
func RejectSuite(fixtures []Program) []Case {
	cases := make([]Case, len(fixtures))
	sem := make(chan struct{}, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for i, f := range fixtures {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			cases[i] = Reject(f.Path, f.Src, f.Opt)
			<-sem
		}()
	}
	wg.Wait()
	return cases
}
