package dap

import (
	"strings"
	"testing"
)

func testScope(vars map[string]dval) scopeOf {
	return func(name string) (dval, bool, error) {
		v, ok := vars[name]
		return v, ok, nil
	}
}

func TestEvaluatorOverFrameVariables(t *testing.T) {
	sc := testScope(map[string]dval{
		"a": {kind: vInt, i: 6}, "b": {kind: vInt, i: -4}, "ok": {kind: vBool, b: true},
		"s": {kind: vString, s: "héllo"}, "f": {kind: vFloat, f: 1.5}, "c": {kind: vChar, i: 'x'},
	})
	for expr, want := range map[string]string{
		"a * 10 + b":                     "56",
		"a / b":                          "-1",
		"a % 4":                          "2",
		"-a":                             "-6",
		"2 ** 10":                        "1024",
		"a == 6 && b != 6":               "true",
		"a ≥ 7 || ¬ok":                   "false",
		"a <= 6 => b < 0":                "true",
		"if a > b then a else b":         "6",
		"(a + b) * 2":                    "4",
		"s = \"héllo\"":                  "true",
		"s ++ \"!\"":                     "\"héllo!\"",
		"s == \"a==b\"":                  "false",
		"f * 2.0":                        "3",
		"c = 'x'":                        "true",
		"9223372036854775807 +% 1":       "-9223372036854775808",
		"-9223372036854775807 - 1 = b*0": "false",
	} {
		v, err := evalString(expr, sc)
		if err != nil {
			t.Errorf("%s: %v", expr, err)
			continue
		}
		if v.String() != want {
			t.Errorf("%s = %s, want %s", expr, v, want)
		}
	}
	for expr, why := range map[string]string{
		"9223372036854775807 + 1": "overflow",
		"a / 0":                   "division by zero",
		"a + ok":                  "does not apply",
		"zz":                      "not a variable",
		"a = s":                   "cannot compare",
		"sq a":                    "does not evaluate",
		"a +":                     "\"a +\"",
	} {
		if _, err := evalString(expr, sc); err == nil || !strings.Contains(err.Error(), why) {
			t.Errorf("%s: error %v, want %q", expr, err, why)
		}
	}
}

func TestHitConditionsAndLogMessages(t *testing.T) {
	for cond, hits := range map[string][]bool{
		"3":    {false, false, true, false},
		"== 2": {false, true, false, false},
		">= 2": {false, true, true, true},
		"> 2":  {false, false, true, true},
		"% 2":  {false, true, false, true},
	} {
		h, err := parseHitCondition(cond)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range hits {
			if h.holds(i+1) != want {
				t.Errorf("hit condition %q at hit %d: %v", cond, i+1, !want)
			}
		}
	}
	if _, err := parseHitCondition("< 3"); err == nil {
		t.Error("hit condition < 3 accepted")
	}
	tmpl, err := parseLogMessage("x = {x}, {{literal}}, twice {x * 2}, {nope}")
	if err != nil {
		t.Fatal(err)
	}
	got := tmpl.render(testScope(map[string]dval{"x": {kind: vInt, i: 21}}))
	if got != "x = 21, {literal}, twice 42, <nope is not a variable of the frame>" {
		t.Fatalf("log message: %q", got)
	}
}
