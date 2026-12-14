package compiler

import (
	"fmt"
	"strings"
	"testing"
)

// A match of an Int against literals whose arms are all constants is one
// load from a constant table (switch-to-lookup-table): keys below, inside
// the holes of and above the listed range read the default arm, negative
// and repeated keys keep the first arm's value.
func TestMatchLookupTable(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::lookup where
  fn tab (k : Int) : Int = match k with
    | -2 => 1000
    | -1 => 2000
    | 0 => 7
    | 1 => 11
    | 1 => 99
    | 3 => 13
    | 4 => 0 - 5
    | 6 => 17
    | _ => 42

  fn main (k : Int) : () ! {Io} = println (tab k)
`)
	want := map[int]string{-4: "42", -3: "42", -2: "1000", -1: "2000", 0: "7", 1: "11", 2: "42", 3: "13", 4: "-5", 5: "42", 6: "17", 7: "42", 1000: "42"}
	var runs []entryRun
	for k, v := range want {
		runs = append(runs, entryRun{args: []string{fmt.Sprint(k)}, stdout: v + "\n"})
	}
	runEntry(t, "lookup.hi", src, runs)
}

// The lowering is a table in the constant pool: the listing holds no
// comparison chain over the keys.
func TestMatchLookupTableListing(t *testing.T) {
	t.Parallel()
	var src strings.Builder
	src.WriteString("module example::lookup_asm where\n  fn tab (k : Int) : Int = match k with\n")
	for i := range 64 {
		fmt.Fprintf(&src, "    | %d => %d\n", i, i*i+3)
	}
	src.WriteString("    | _ => 0\n\n  fn main (k : Int) : Int = tab k\n")
	out, rep, err := Compile([]byte(src.String()), Options{Target: "x86_64-unknown-linux-gnu", TargetCPU: "x86-64", Emit: "asm", Solver: "z3", SourcePath: "lookup_asm.hi"})
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	listing := string(out)
	if !strings.Contains(listing, ".Lwords.") {
		t.Fatalf("no constant table in the listing:\n%s", listing)
	}
	if n := strings.Count(listing, "cmp "); n > 8 {
		t.Fatalf("%d comparisons, want a range test and a load:\n%s", n, listing)
	}
}
