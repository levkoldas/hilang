package fusion

import "testing"

const tensors = `module example::tensors where
  total fn ramp (m : Matrix) (n : Int) (k : Int) : Matrix
    decreases n * n - k
    = if n * n ≤ k then m else ramp (matrix_set m (k / n) (k % n) (k * 3 % 17 - 8)) n (k + 1)

  // The trace of A·Bᵀ + 2A, read element by element.
  total fn diagSum (a : Matrix) (b : Matrix) (n : Int) (i : Int) : Int
    decreases n - i
    = if n ≤ i then 0 else matrix_get (matrix_add (matrix_mul a (matrix_transpose b)) (matrix_scale 2 a)) i i + diagSum a b n (i + 1)

  total fn main (n : Int) : Int
    = let a = ramp (matrix_new n n) n 0 in let b = ramp (matrix_new n n) n 0 in let u = println (diagSum a b n 0) in matrix_get (matrix_sub a (matrix_mul b a)) 0 n
`

// tensor-lower computes each element read of a matrix expression with a
// loop over the product's inner dimension and no intermediate matrix:
// natively the trace comes out as before, and an element read out of
// bounds still traps with 70.
func TestTensorLowerRunsNatively(t *testing.T) {
	v := view(t, tensors)
	out, ls, err := LowerTensors(v)
	if err != nil {
		t.Fatal(err)
	}
	if len(ls) != 2 || ls[0].Products != 1 {
		t.Fatalf("lowered %v", ls)
	}
	stdout, code := runBoth(t, v, out, "12")
	if stdout != "3480\n" || code != 70 {
		t.Fatalf("printed %q, exited %d", stdout, code)
	}
}
