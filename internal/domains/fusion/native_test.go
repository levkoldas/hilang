package fusion

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/codegen"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/query"
)

// view elaborates a HILANG module and loads its domain view.
func view(t *testing.T, src string) *domains.View {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	return domains.Load(&md)
}

// readmit re-admits a transformed module through the kernel as the
// registry does for a domain transform.
func readmit(t *testing.T, md *core.ModuleData) core.ModuleData {
	t.Helper()
	out, err := core.Recertify(*md)
	if err != nil {
		t.Fatalf("recertify: %v", err)
	}
	return checked(t, out)
}

// checked admits md through the kernel and returns the checked module,
// as the mid-end receives it.
func checked(t *testing.T, md core.ModuleData) core.ModuleData {
	t.Helper()
	data := core.Encode(md)
	out, err := core.CheckAndDecode(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)}, nil)
	if err != nil {
		t.Fatalf("kernel: %v", err)
	}
	return out
}

// compile compiles md for an x86-64 CPU (`x86-64`, `x86-64-v3`) with the
// native backend at --opt=0: the tests compare what the code computes.
func compile(t *testing.T, md core.ModuleData, cpuName string) (*backend.Object, backend.Report, backend.Features) {
	t.Helper()
	cpu, err := backend.ParseCPU(backend.X86_64, cpuName, nil)
	if err != nil {
		t.Fatal(err)
	}
	store, err := query.NewStore("")
	if err != nil {
		t.Fatal(err)
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	obj, rep, err := backend.Emit(md, hash.Bytes(core.Encode(md)), backend.Options{Target: backend.X86_64, CPU: cpu}, engine)
	if err != nil {
		t.Fatalf("backend: %v", err)
	}
	return obj, rep, cpu
}

// native compiles md for x86-64 Linux, runs it with args and returns its
// standard output and exit status.
func native(t *testing.T, md core.ModuleData, args ...string) (string, int) {
	t.Helper()
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("x86-64 Linux host required")
	}
	obj, _, cpu := compile(t, md, "x86-64")
	exe, err := codegen.Executable(codegen.Unit{Triple: "x86_64-unknown-linux-gnu", Object: obj, CPU: cpu}, nil)
	if err != nil {
		t.Fatalf("link: %v", err)
	}
	path := filepath.Join(t.TempDir(), "a.out")
	if err := os.WriteFile(path, exe, 0o755); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	cmd := exec.Command(path, args...)
	cmd.Stdout = &out
	err = cmd.Run()
	var exit *exec.ExitError
	switch {
	case errors.As(err, &exit):
		return out.String(), exit.ExitCode()
	case err != nil:
		t.Fatal(err)
	}
	return out.String(), 0
}

// runBoth runs the module before and after a transform natively with
// args and requires the same output and exit status; it returns them.
func runBoth(t *testing.T, before *domains.View, after *core.ModuleData, args ...string) (string, int) {
	t.Helper()
	out := readmit(t, after)
	wantOut, wantCode := native(t, checked(t, *before.Data), args...)
	gotOut, gotCode := native(t, out, args...)
	if gotOut != wantOut || gotCode != wantCode {
		t.Fatalf("transformed program printed %q and exited %d, the original %q and %d", gotOut, gotCode, wantOut, wantCode)
	}
	return gotOut, gotCode
}
