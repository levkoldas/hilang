package fusion

import "testing"

const memo = `module example::memo where
  // Binomial coefficients by Pascal's rule and Fibonacci numbers: both
  // recursions revisit the same calls exponentially often.
  @[incr]
  total fn choose (n : Int) (k : Int) : Int
    decreases n
    = if k ≤ 0 ∨ k ≥ n then 1 else choose (n - 1) (k - 1) + choose (n - 1) k

  @[incr]
  total fn fib (n : Int) : Int
    decreases n
    = if n < 2 then n else fib (n - 1) + fib (n - 2)

  total fn main (n : Int) : Int = let u = println (fib n) in let w = println (choose (n * 2 / 3) (n / 3)) in 0
`

// incr-name names every call of choose and fib by its arguments and
// reuses recorded results: the kernel re-admits the module, small inputs
// give what the plain recursion gives, and fib 90 and C(60, 30), out of
// reach of the plain recursion, come out at once.
func TestIncrNameRunsNatively(t *testing.T) {
	v := view(t, memo)
	out, ms, err := Memoize(v)
	if err != nil {
		t.Fatal(err)
	}
	if len(ms) != 2 || ms[0].Decl != "choose" || len(ms[0].Names) != 2 {
		t.Fatalf("memoized %v", ms)
	}
	if stdout, code := runBoth(t, v, out, "20"); stdout != "6765\n1716\n" || code != 0 {
		t.Fatalf("n = 20: printed %q, exited %d", stdout, code)
	}
	stdout, code := native(t, readmit(t, out), "90")
	if stdout != "2880067194370816120\n118264581564861424\n" || code != 0 {
		t.Fatalf("n = 90: printed %q, exited %d", stdout, code)
	}
}
