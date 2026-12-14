package verify

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"hilang/internal/compiler"
)

// Kernel runs the accept/reject corpus under dir: every dir/accept/*.hi
// must pass the CORE kernel and every dir/reject/*.hi must be rejected
// by elaboration or the kernel (a syntax error is a broken corpus entry,
// not a rejection).
func Kernel(dir string, opt compiler.Options) ([]Case, error) {
	var out []Case
	for _, expect := range []string{"accept", "reject"} {
		files, err := filepath.Glob(filepath.Join(dir, expect, "*.hi"))
		if err != nil {
			return nil, err
		}
		sort.Strings(files)
		for _, path := range files {
			src, err := os.ReadFile(path)
			if err != nil {
				return nil, err
			}
			o := opt
			o.Emit, o.SourcePath = "check", path
			_, rep, cerr := compiler.Compile(src, o)
			c := Case{Name: path, Mode: "kernel", Target: expect, Status: "pass"}
			code := errorCode(rep.Diagnostics)
			switch {
			case expect == "accept" && cerr != nil:
				c.Status, c.Detail = "fail", "rejected: "+firstError(rep.Diagnostics)
			case expect == "reject" && cerr == nil:
				c.Status, c.Detail = "fail", "accepted"
			case expect == "reject" && code != "E.ELABORATE" && code != "E.CHECK":
				c.Status, c.Detail = "fail", fmt.Sprintf("rejected by %s, not the kernel: %s", code, firstError(rep.Diagnostics))
			case expect == "reject":
				c.Detail = firstError(rep.Diagnostics)
			}
			out = append(out, c)
		}
	}
	return out, nil
}

func errorCode(diags []string) string {
	for _, line := range diags {
		var d struct{ Severity, Code string }
		if json.Unmarshal([]byte(line), &d) == nil && d.Severity == "error" {
			return d.Code
		}
	}
	return ""
}
