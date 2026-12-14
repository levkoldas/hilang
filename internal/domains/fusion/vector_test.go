package fusion

import (
	"strings"
	"testing"
)

const vectors = `module example::vectors where
  @[open] import std::vector

  total fn ramp (a : Array Int) (n : Int) (i : Int) : Array Int
    decreases n - i
    = if i ≥ n then a else ramp (array_set a i (i * 7 + 1)) n (i + 1)

  // A dot product, a scaled array and a fold, each over one loop.
  total fn dot (a : Array Int) (b : Array Int) : Int = vecSum (vecZip (fn (x : Int) (y : Int) => x *% y) a b)

  total fn scaled (a : Array Int) : Array Int = vecMap (fn (x : Int) => x +% 3) (vecMap (fn (x : Int) => x *% 2) a)

  total fn biggest (a : Array Int) : Int = vecFold (fn (m : Int) (x : Int) => if x > m then x else m) 0 (vecMap (fn (x : Int) => x ^ 5) a)

  total fn main (n : Int) : Int
    = let a = ramp (array_new n 0) n 0 in let b = ramp (array_new n 0) n 0 in let s = scaled a in let u = println (dot a b) in let w = println (array_get s (n - 1)) in let z = println (biggest b) in vecSum s % 256
`

// vector-fuse replaces each std::vector pipeline by one counted loop over
// the source array: no intermediate array is allocated, the kernel
// re-admits the module and natively it computes what the stages compute.
func TestVectorFuseRunsNatively(t *testing.T) {
	v := view(t, vectors)
	out, ps, err := Fuse(v, true)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, p := range ps {
		got = append(got, p.Decl+":"+strings.Join(p.Stages, ",")+">"+p.Consumer)
	}
	if strings.Join(got, " ") != "dot:zip>vecSum scaled:map,map> biggest:map>vecFold" {
		t.Fatalf("fused %v", got)
	}
	// n = 100: a = b = 7i + 1. Σ (7i + 1)² = 16 158 550; s[99] = 2·694 + 3;
	// the largest (7i + 1) xor 5; Σ s = 2·34 750 + 300 = 69 800, mod 256 168.
	stdout, code := runBoth(t, v, out, "100")
	if stdout != "16158550\n1391\n691\n" || code != 168 {
		t.Fatalf("printed %q, exited %d", stdout, code)
	}
}
