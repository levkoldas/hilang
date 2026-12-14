package toolkit

import (
	"strings"
	"testing"
)

func TestCGRASchedule(t *testing.T) {
	src := "perform cgra(load0,mem,0) perform cgra(load1,mem,0) perform cgra(load2,mem,0) perform cgra(add,alu,2)"
	lines, ii, ops, active, err := simulateCGRASchedule(src)
	if err != nil {
		t.Fatal(err)
	}
	if !active || ii != 2 || ops != 4 {
		t.Fatalf("unexpected schedule: ii=%d ops=%d active=%v", ii, ops, active)
	}
	joined := strings.Join(lines, " ")
	if !strings.Contains(joined, "II=2") || !strings.Contains(joined, "load0@PE0,c0") {
		t.Fatalf("unexpected evidence: %s", joined)
	}
}
