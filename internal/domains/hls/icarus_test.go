package hls

import (
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The generated Verilog, compiled and simulated by Icarus Verilog (an
// independent Verilog implementation), computes the design's dataflow.
func TestVerilogUnderIcarus(t *testing.T) {
	iverilog, err := exec.LookPath("iverilog")
	if err != nil {
		t.Skip("iverilog not installed")
	}
	vvp, err := exec.LookPath("vvp")
	if err != nil {
		t.Skip("vvp not installed")
	}
	r := rand.New(rand.NewPCG(13, 14))
	classes := []string{"add", "sub", "mul", "and", "or", "xor"}
	for iter := range 20 {
		d := Design{Decl: fmt.Sprint("d", iter), Units: map[string]Unit{}, index: map[string]int{}}
		for _, c := range classes {
			d.Units[c] = Unit{Count: 1 + r.IntN(2), Latency: 1 + r.IntN(3)}
		}
		values := []string{"a", "b", "c"}
		for k := range 2 + r.IntN(8) {
			name := fmt.Sprint("n", k)
			d.index[name] = len(d.Nodes)
			d.Nodes = append(d.Nodes, Node{Name: name, Class: classes[r.IntN(len(classes))],
				Args: []string{values[r.IntN(len(values))], values[r.IntN(len(values))]}})
			values = append(values, name)
		}
		d.Outputs = []string{values[len(values)-1]}
		s := d.ListSchedule()
		b := d.Bind(s)
		src := d.Verilog(s, b)
		m, err := parseRTL(src)
		if err != nil {
			t.Fatal(err)
		}
		in := map[string]uint64{}
		var ports []string
		var decls strings.Builder
		for _, name := range m.inputs {
			in[name] = r.Uint64()
			fmt.Fprintf(&decls, "  reg [63:0] %s = 64'd%d;\n", name, in[name])
			ports = append(ports, name)
		}
		out := "out_" + d.Outputs[0]
		ports = append(ports, out)
		tb := fmt.Sprintf(`module tb;
  reg clk = 0, rst = 1;
%s  wire [63:0] %s;
  %s dut(clk, rst, %s);
  integer i;
  initial begin
    #1 clk = 1; #1 clk = 0; rst = 0;
    for (i = 0; i < %d; i = i + 1) begin #1 clk = 1; #1 clk = 0; end
    $display("%%0d", %s);
    $finish;
  end
endmodule
`, decls.String(), out, d.Decl, strings.Join(ports, ", "), s.Latency+1, out)
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "dut.v"), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "tb.v"), []byte(tb), 0o644); err != nil {
			t.Fatal(err)
		}
		sim := filepath.Join(dir, "sim")
		if msg, err := exec.Command(iverilog, "-o", sim, filepath.Join(dir, "tb.v"), filepath.Join(dir, "dut.v")).CombinedOutput(); err != nil {
			t.Fatalf("iverilog: %v\n%s\n%s", err, msg, src)
		}
		got, err := exec.Command(vvp, sim).Output()
		if err != nil {
			t.Fatal(err)
		}
		value, err := strconv.ParseUint(strings.TrimSpace(strings.Split(string(got), "\n")[0]), 10, 64)
		if err != nil {
			t.Fatalf("vvp printed %q", got)
		}
		d.runDataflow(in)
		if want := in[d.Outputs[0]]; value != want {
			t.Fatalf("%s: Icarus computes %d, the design %d\n%s", d.Decl, value, want, src)
		}
	}
}
