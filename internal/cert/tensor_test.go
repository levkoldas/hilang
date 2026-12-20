package cert

import "testing"

// A tensor-equal claim holds exactly when the two expressions are equal
// matrices: every identity the e-graph uses is proved, a wrong one fails.
func TestTensorEqualDecidesTheClaim(t *testing.T) {
	for _, tc := range []struct {
		claim string
		ok    bool
	}{
		{"T(T(L0))\nL0", true},
		{"T(*(L0,L1))\n*(T(L1),T(L0))", true},
		{"*(*(L0,L1),L2)\n*(L0,*(L1,L2))", true},
		{"+(*(L0,L1),*(L0,L2))\n*(L0,+(L1,L2))", true},
		{"k(S0,*(L0,L1))\n*(L0,k(S0,L1))", true},
		{"-(+(L0,L1),L1)\nL0", true},
		{"T(*(L0,L1))\n*(T(L0),T(L1))", false}, // order not reversed
		{"*(L0,L1)\n*(L1,L0)", false},          // products do not commute
		{"k(S0,L0)\nk(S1,L0)", false},
		{"+(L0,L0)\nL0", false},
		{"L0", false},
		{"L0\nL0)", false},
	} {
		if err := checkTensorEqual([]byte(tc.claim)); (err == nil) != tc.ok {
			t.Errorf("%q: got %v, want ok=%t", tc.claim, err, tc.ok)
		}
	}
}
