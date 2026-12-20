package verify

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"hilang/internal/compiler"
)

// Kernel runs the accept/reject corpus under dir: every dir/accept/*.hi
// must pass the CORE kernel and every dir/reject/*.hi must be rejected
// by elaboration or the kernel with the diagnostic its expect-error line
// declares (a syntax error, a missing import or a rejection for another
// reason is a broken corpus entry, not a rejection).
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
			c := Case{Name: path, Mode: "kernel", Target: expect, Status: "pass"}
			if expect == "accept" {
				o := opt
				o.Emit, o.SourcePath = "check", path
				if _, rep, cerr := compiler.Compile(src, o); cerr != nil {
					c.Status, c.Detail = "fail", "rejected: "+firstError(rep.Diagnostics)
				}
				out = append(out, c)
				continue
			}
			want, detail, err := rejection(path, src, opt)
			switch {
			case err != nil:
				c.Status, c.Detail = "fail", err.Error()
			case want.Code != "E.ELABORATE" && want.Code != "E.CHECK":
				c.Status, c.Detail = "fail", fmt.Sprintf("declares %s: a kernel corpus entry is rejected by elaboration or the kernel", want.Code)
			default:
				c.Detail = detail
			}
			out = append(out, c)
		}
	}
	return out, nil
}
