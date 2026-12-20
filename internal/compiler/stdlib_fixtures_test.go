package compiler

import (
	"os/exec"
	"runtime"
	"testing"
)

// stdlibCases exercise the systems library end to end: std::persistent's
// Patricia maps, measured maps and radix vectors (every old version still
// valid after later updates), std::string and std::char (UTF-8 text,
// search, parsing, the builder, scalar values), std::hash, std::hashmap
// and std::vec updated in place (removals by backward shift among them),
// and std::os over a scratch directory the program creates and removes.
var stdlibCases = []executionCase{
	{"stdlib_collections.hi", 0, "10000\n[10000, 99980001, -1]\n1333433330000\n5\n[3, 2, 0]\n[and, bat, cat, hat, the]\n[true, true, false]\n8521812070522883862\n100000\n[233331, 14999850000]\n[10, 2, 3]\n[20, 4, 6]\n[10, 2, 3, 7, 8]\n[true, true]\n", nil},
	{"stdlib_text.hi", 0, "héllo, wörld 🌍\n[19, 14, 24]\na|b,|c|\n3\n[42, -9223372036854775808, -1, 7, -1, -1, -1]\n-9223372036854775808\n[8, -1]\n[true, true, true, false]\n[Zebra, app, apple, pear, äpfel]\ntrue\nn=-120ß\n[97, 233, 8364, 127757]\n[1, 2, 3, 4]\n[-1, -1, 960]\n[true, true, false, true]\n[Q, q, π, �]\n€🌍\n9\ntrue\n", nil},
	{"stdlib_persistent.hi", 0, "[-9223372036854775808, -3, 0, 5, 42, 1000000]\n[1, -30, 0, 7, 10000000]\n10000057\n65\n1000\n-5000\n850\n-37178\n1500\n489999\n500\n41541750\n", nil},
	{"stdlib_os.hi", 0, "[0, 17, 0, 0, 0]\nfirst line\nsecond line\n[23, 6, -2]\n[true, true, false]\n[a.txt, b.txt]\n[0, 39]\n[a.txt, c.txt]\n[first line, second line]\n[0, 0, 2, 0]\nfalse\n[true, true]\ntrue\n", nil},
}

// The library fixtures run with the same output on every target
// TestArraysRunOnHostAndWasm covers: x86-64 natively for the baseline, v2
// and this machine's CPU, and wasm32/wasm64 under node's WASI.
func TestStdlibFixturesRunOnHostAndWasm(t *testing.T) {
	t.Parallel()
	shim := writeWasiShim(t)
	node, nodeErr := exec.LookPath("node")
	type build struct{ target, cpu string }
	for _, tc := range stdlibCases {
		t.Run(tc.file, func(t *testing.T) {
			t.Parallel()
			builds := []build{{"wasm32-wasi", ""}, {"wasm64-wasi", ""}}
			if runtime.GOARCH == "amd64" {
				builds = append(builds,
					build{"x86_64-unknown-linux-gnu", "x86-64"},
					build{"x86_64-unknown-linux-gnu", "x86-64-v2"},
					build{"x86_64-unknown-linux-gnu", "native"},
				)
			}
			for _, b := range builds {
				cmd := exec.Command(compileCase(t, tc, b.target, b.cpu))
				if b.cpu == "" {
					if nodeErr != nil {
						t.Logf("%s: node not installed; wasm not executed", b.target)
						continue
					}
					cmd = exec.Command(node, shim, cmd.Path)
				}
				runExecutable(t, cmd, tc, b.target+" "+b.cpu)
			}
		})
	}
}
