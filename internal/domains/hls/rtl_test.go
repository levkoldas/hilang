package hls

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestListSchedulePreservesPriorityAndSourceOrder(t *testing.T) {
	d := Design{
		Units: map[string]Unit{"mul": {Count: 1, Latency: 2}, "add": {Count: 2, Latency: 1}},
		Nodes: []Node{
			{"idle", "mul", []string{"a", "b"}},
			{"first", "mul", []string{"a", "c"}},
			{"second", "mul", []string{"b", "c"}},
			{"uses_first", "add", []string{"first", "a"}},
			{"uses_second", "add", []string{"second", "b"}},
			{"join", "add", []string{"uses_first", "uses_first", "uses_second"}},
		},
		index: make(map[string]int),
	}
	for i, n := range d.Nodes {
		d.index[n.Name] = i
	}
	// The critical multiplies beat the earlier idle one. They have
	// equal ALAP priority, so the first gets the only multiplier.
	s := d.ListSchedule()
	want := []int{4, 0, 2, 2, 4, 5}
	if !slices.Equal(s.Start, want) || s.Latency != 6 {
		t.Fatalf("got %+v; want starts %v and latency 6", s, want)
	}
	if err := d.VerifySchedule(s); err != nil {
		t.Fatal(err)
	}
}

// Random dataflow graphs over every operation (arithmetic, logic, signed
// comparisons, multiplexers), scheduled under resource limits with
// multi-cycle units and bound to shared registers, produce Verilog whose
// simulation matches the dataflow.
func TestVerilogSimulatesLikeTheDataflow(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 12))
	ops := []string{"add", "sub", "mul", "and", "or", "xor", "lt", "le", "gt", "ge", "eq", "ne", "mux"}
	for iter := range 200 {
		d := Design{Decl: fmt.Sprint("d", iter), Units: map[string]Unit{}, index: map[string]int{}}
		for _, op := range ops {
			d.Units[unitOf[op]] = Unit{Count: 1 + r.IntN(2), Latency: 1 + r.IntN(3)}
		}
		values := []string{"a", "b", "c"}
		for k := range 2 + r.IntN(8) {
			name := fmt.Sprint("n", k)
			op := ops[r.IntN(len(ops))]
			args := make([]string, arity(op))
			for i := range args {
				args[i] = values[r.IntN(len(values))]
			}
			d.index[name] = len(d.Nodes)
			d.Nodes = append(d.Nodes, Node{Name: name, Op: op, Args: args})
			values = append(values, name)
		}
		d.Outputs = []string{values[len(values)-1], values[3+r.IntN(len(values)-3)]}
		s := d.ListSchedule()
		if err := d.VerifySchedule(s); err != nil {
			t.Fatal(err)
		}
		b := d.Bind(s)
		if err := d.VerifyBinding(s, b); err != nil {
			t.Fatal(err)
		}
		src := d.Verilog(s, b)
		if err := d.CheckVerilog(src); err != nil {
			t.Fatalf("%v\n%s", err, src)
		}
	}
}

func TestRTLSimulationCommitsWritesTogether(t *testing.T) {
	d := Design{
		Decl:    "copy",
		Nodes:   []Node{{"x", "add", []string{"a"}}, {"y", "add", []string{"b"}}},
		Outputs: []string{"x", "y"},
	}
	// The last state swaps two sparse registers. Reading a value already
	// written in that state would make both outputs equal.
	const src = `module copy(input [63:0] a, input [63:0] b);
0: begin
  r[99999] <= a;
  r[2] <= b;
end
2: begin
  r[2] <= r[99999];
  r[99999] <= r[2];
end
assign out_x = r[2];
assign out_y = r[99999];
endmodule`
	if err := d.CheckVerilog(src); err != nil {
		t.Fatal(err)
	}
}
