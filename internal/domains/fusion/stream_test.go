package fusion

import (
	"strings"
	"testing"
)

const pipelines = `module example::pipelines where
  @[open] import std::list

  total fn triple (x : Int) : Int = x * 3

  total fn upto (n : Int) : List Int = if n ≤ 0 then Nil else Cons n (upto (n - 1))

  // 3x for the even x, plus one each, summed.
  total fn evens (xs : List Int) : Int
    = foldl (fn (acc : Int) (y : Int) => acc + y) 0 (map (fn (x : Int) => x + 1) (map triple (filter (fn (x : Int) => x % 2 = 0) xs)))

  total fn positives (xs : List Int) : Nat = length (filter (fn (x : Int) => x > 2) xs)

  total fn squares (xs : List Int) : Int = sum (map (fn (x : Int) => x * x) xs)

  total fn shifted (xs : List Int) : List Int = map (fn (x : Int) => x - 1) (filter (fn (x : Int) => x > 5) xs)

  // Division may trap with another code than the sum's overflow: not fused.
  total fn quotients (xs : List Int) : Int = sum (map (fn (x : Int) => 100 / x) xs)

  total fn main (n : Int) : Int
    = let xs = upto n in let u = println (evens xs) in let w = println (positives xs) in let z = println (squares xs) in let s = println (sum (shifted xs)) in quotients xs % 256
`

// stream-fuse replaces each pipeline by one loop over the source list:
// the kernel re-admits the module, and natively it prints and exits what
// the stage-by-stage program does.
func TestStreamFuseRunsNatively(t *testing.T) {
	v := view(t, pipelines)
	out, ps, err := Fuse(v, false)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, p := range ps {
		got = append(got, p.Decl+":"+strings.Join(p.Stages, ",")+">"+p.Consumer)
	}
	if strings.Join(got, " ") != "evens:filter,map,map>foldl positives:filter>length squares:map>sum shifted:filter,map>" {
		t.Fatalf("fused %v", got)
	}
	for _, d := range out.Decls {
		if d.Name == "evens" && strings.Contains(d.Body.String(), "std::list::map") {
			t.Fatalf("evens still maps: %s", d.Body)
		}
	}
	// upto 40: evens 2..40 → Σ (3x + 1) = 3·420 + 20; 38 above 2;
	// Σ x² = 22140; Σ (x − 1) over 6..40 = 770; Σ 100/x = 412, mod 256 156.
	stdout, code := runBoth(t, v, out, "40")
	if stdout != "1280\n38\n22140\n770\n" || code != 156 {
		t.Fatalf("printed %q, exited %d", stdout, code)
	}
}
