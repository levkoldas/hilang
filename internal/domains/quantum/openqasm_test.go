package quantum

import (
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// The reference OpenQASM 3 parser (the openqasm3 Python package) accepts
// every emitted program, measurements included.
func TestQASMAcceptedByReferenceParser(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not installed")
	}
	if exec.Command(python, "-c", "import openqasm3.parser").Run() != nil {
		t.Skip("the openqasm3 parser is not installed (pip install 'openqasm3[parser]')")
	}
	r := rand.New(rand.NewPCG(15, 16))
	names := []string{"h", "x", "y", "z", "s", "sdg", "t", "tdg", "cnot", "cz", "swap", "measure", "alloc"}
	dir := t.TempDir()
	var files []string
	for i := range 30 {
		c := Circuit{Decl: "c", N: 2 + r.IntN(3)}
		for range 12 {
			name := names[r.IntN(len(names))]
			g := Gate{Name: name, Qubits: []int{r.IntN(c.N)}}
			if arity[name] == 2 {
				g.Qubits = append(g.Qubits, (g.Qubits[0]+1)%c.N)
			}
			if name == "measure" {
				g.Bit = c.Bits
				c.Bits++
			} else if c.Bits > 0 && r.IntN(3) == 0 {
				g.Cond = &Control{Bit: r.IntN(c.Bits), Value: r.IntN(2) == 0}
			}
			c.Gates = append(c.Gates, g)
		}
		text, err := QASM(c)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, "p"+string(rune('a'+i%26))+string(rune('a'+i/26))+".qasm")
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		files = append(files, path)
	}
	script := "import sys, openqasm3\nfor f in sys.argv[1:]:\n    openqasm3.parse(open(f).read())\n"
	if out, err := exec.Command(python, append([]string{"-c", script}, files...)...).CombinedOutput(); err != nil {
		t.Fatalf("reference parser rejected a program: %v\n%s", err, out)
	}
}
