package fusion

import (
	"strings"
	"testing"
)

const gradients = `module example::gradients where
  @[open] import std::ad

  @[grad]
  total fn soft (x : Float) : Float = if x > 0.0 then x * x else 0.0 - x

  // f(x, y) = x²y + √x / y − soft y.
  @[grad]
  total fn f (x : Float) (y : Float) : Float = let s = x * x in s * y + float_sqrt x / y - soft y

  // ∂f/∂x at (4, 2) = 2·4·2 + 1/(2·2·2) = 16.125; ∂f/∂y = 16 − 2/4 − 4 = 11.5;
  // soft′(−3) = −1.
  total fn main (n : Int) : Int
    = let dx = perform jvp2(f, 4.0, 2.0, 1.0, 0.0) in let dy = perform jvp2(f, 4.0, 2.0, 0.0, 1.0) in let u = println (dx * 1000.0) in let w = println (dy * 1000.0) in int_of_float (perform jvp(soft, 0.0 - 3.0, 1.0)) + 1
`

// ad-lower generates f_jvp and soft_jvp, checked against finite
// differences, and replaces std::ad's operations by their calls: the
// kernel re-admits the module, no AD label is left, and natively the
// derivatives come out exact.
func TestADLowerRunsNatively(t *testing.T) {
	v := view(t, gradients)
	out, gs, err := Differentiate(v)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, g := range gs {
		names = append(names, g.Function)
		if g.Checked == 0 {
			t.Fatalf("%s: no finite-difference comparison", g.Decl)
		}
	}
	if strings.Join(names, " ") != "soft_jvp f_jvp" {
		t.Fatalf("derivatives %v", names)
	}
	for _, d := range out.Decls {
		if strings.Contains(d.Effect.String(), "AD") || (d.Body != nil && strings.Contains(d.Body.String(), "jvp2(")) {
			t.Fatalf("%s still performs AD: %s %v", d.Name, d.Effect, d.Body)
		}
	}
	stdout, code := native(t, readmit(t, out), "0")
	if stdout != "16125\n11500\n" || code != 0 {
		t.Fatalf("printed %q, exited %d", stdout, code)
	}
}
