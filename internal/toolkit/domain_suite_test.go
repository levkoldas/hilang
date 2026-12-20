package toolkit

import (
	"strings"
	"testing"

	"hilang/internal/compiler"
	"hilang/internal/hash"
)

// A suite passes only on evidence: the foundational suites over real
// sources, a domain tool only when it measured something, and nothing
// that fails to compile or exits non-zero passes.
func TestDomainSuiteOutcomes(t *testing.T) {
	seen := map[string]bool{}
	for _, name := range foundationalSuites {
		seen[name] = true
	}
	for _, tool := range domainTools {
		if seen[tool.Name] {
			t.Fatalf("suite %q is registered twice", tool.Name)
		}
		seen[tool.Name] = true
	}

	opt := compiler.Options{Solver: "kernel"}
	statuses := func(srcs ...Source) map[string]domainSuiteResult {
		out := map[string]domainSuiteResult{}
		for _, r := range runFoundationalSuites(srcs, opt) {
			out[r.Name] = r
		}
		return out
	}
	ok := statuses(sourceOf(t, "../../testdata/fact.hi"), sourceOf(t, "../../testdata/bank.hi"))
	for _, name := range foundationalSuites {
		if ok[name].Status != "pass" {
			t.Fatalf("%s on fact.hi and bank.hi: %+v", name, ok[name])
		}
	}
	if ev := ok["codegen"].Evidence; !strings.HasPrefix(ev, "1 native executables") || !strings.Contains(ev, "bank.hi") {
		t.Fatalf("codegen evidence %q: want fact.hi built and bank.hi (its entry performs the unhandled Txn) listed without native code", ev)
	}
	bad := statuses(sourceOf(t, "../../testdata/kernel/reject/linear_twice.hi"))
	if bad["check"].Status != "fail" || !strings.Contains(bad["check"].Evidence, "linear variable x used more than once") {
		t.Fatalf("check on a kernel reject fixture: %+v", bad["check"])
	}
	if bad["codegen"].Status == "pass" || bad["validation"].Status != "skip" {
		t.Fatalf("codegen and validation without an executable: %+v, %+v", bad["codegen"], bad["validation"])
	}

	if status, ev := domainToolOutcome("hirt", domainReport{Metrics: map[string]int{"tasks": 0, "slots": 0}}, ExitOK); status != "skip" {
		t.Fatalf("a tool that measured nothing: %s (%s)", status, ev)
	}
	if status, ev := domainToolOutcome("hirt", domainReport{Metrics: map[string]int{"tasks": 3, "slots": 8}}, ExitOK); status != "pass" || ev != "slots=8 tasks=3" {
		t.Fatalf("a tool that measured: %s (%s)", status, ev)
	}
	failing := domainReport{Metrics: map[string]int{"tasks": 3}, Findings: []domainFinding{{Code: "E.RT", Severity: "error", Message: "unschedulable"}}}
	if status, ev := domainToolOutcome("hirt", failing, ExitError); status != "fail" || !strings.Contains(ev, "E.RT: unschedulable") {
		t.Fatalf("a tool that exited non-zero: %s (%s)", status, ev)
	}
}

// hizk compiles each @[zk] function to a circuit; a function using an
// operation outside +, -, * on Int has no circuit, and the tool fails at
// the operation's span instead of reporting a circuit.
func TestCheckZKRejectsNonArithmeticFunction(t *testing.T) {
	src := []byte("module example::zkbad where\n  @[zk]\n  total fn half (x : Int) : Int = x / 2\n")
	report, code := checkZK(domainInput{Sources: []Source{{Path: "zkbad.hi", Data: src, Hash: hash.Bytes(src)}}})
	if code == ExitOK || report.Metrics["circuits"] != 0 || len(report.Findings) != 1 {
		t.Fatalf("a non-arithmetic @[zk] function: exit %d, metrics %v, findings %+v", code, report.Metrics, report.Findings)
	}
	if f := report.Findings[0]; f.Code != "E.ZK.CIRCUIT" || f.Span.Line != 3 || !strings.Contains(f.Message, "not an arithmetic circuit operation") {
		t.Fatalf("finding %+v", f)
	}
}

func TestCheckCertFailsOnInvalidCertificate(t *testing.T) {
	in := domainInput{
		Sources: []Source{{Path: "cert.hi"}},
		Infos: []SourceInfo{{Module: "example::cert", Decls: []DeclInfo{{
			Kind: "theorem", Name: "",
		}}}},
	}
	report, code := checkCert(in)
	if code == ExitOK {
		t.Fatalf("expected certificate verification failure, got %+v", report)
	}
	if report.Metrics["failed"] != 1 {
		t.Fatalf("expected one failed certificate, got %+v", report.Metrics)
	}
}

func TestStdlibInvariantFindings(t *testing.T) {
	lib, err := DescribeStdlib()
	if err != nil {
		t.Fatal(err)
	}
	expected := map[string]string{}
	laws := 0
	for _, d := range lib.Declarations {
		expected[d.Name] = d.Hash
		if d.Law != "" {
			laws++
		}
	}
	if len(lib.Modules) == 0 || laws == 0 {
		t.Fatalf("the library index lists %d modules and %d laws", len(lib.Modules), laws)
	}
	if got := stdlibInvariantFindings(lib, lib.Manifest, expected); len(got) != 0 {
		t.Fatalf("the checked library produced findings: %+v", got)
	}
	forged := lib
	forged.Declarations = append([]StdlibDecl(nil), lib.Declarations...)
	forged.Declarations[0].Hash = strings.Repeat("0", 64)
	codes := map[string]bool{}
	for _, f := range stdlibInvariantFindings(forged, "bad", expected) {
		codes[f.Code] = true
	}
	if !codes["E.MATH.MANIFEST"] || !codes["E.MATH.HASH"] {
		t.Fatalf("a forged index is not reported: %v", codes)
	}
}

func TestCheckParseRoundTrip(t *testing.T) {
	data := []byte("module example::roundtrip where\n\n  total fn run (n : Int) : Int\n    = n + 1\n")
	s := Source{Path: "roundtrip.hi", Data: data, Hash: hash.Bytes(data)}
	in := domainInput{Sources: []Source{s}, Infos: []SourceInfo{{Module: "example::roundtrip"}}}
	report, code := checkParse(in)
	if code != ExitOK {
		t.Fatalf("valid source failed parse round-trip: %+v", report.Findings)
	}
	if report.Metrics["roundtrips"] != 1 {
		t.Fatalf("expected one round-trip, got %+v", report.Metrics)
	}
}

func TestCheckFTQCCoreQubitLinearity(t *testing.T) {
	linear := []byte("module example::q where\n  @[open] import std::quantum\n  total fn use (1 q : Qubit) : Qubit = q\n")
	s := Source{Path: "qubit.hi", Data: linear, Hash: hash.Bytes(linear)}
	report, code := checkFTQC(domainInput{Sources: []Source{s}})
	if code != ExitOK {
		t.Fatalf("linear qubit failed FTQC: %+v", report.Findings)
	}
	if report.Metrics["coreQubits"] != 1 {
		t.Fatalf("expected one CORE qubit parameter, got %+v", report.Metrics)
	}
	unrestricted := []byte("module example::q where\n  @[open] import std::quantum\n  total fn use (q : Qubit) : Qubit = q\n")
	s = Source{Path: "qubit_bad.hi", Data: unrestricted, Hash: hash.Bytes(unrestricted)}
	report, code = checkFTQC(domainInput{Sources: []Source{s}})
	if code == ExitOK {
		t.Fatalf("unrestricted qubit was not rejected: %+v", report.Metrics)
	}
}

// hisync elaborates its sources with the compiler's CORE, so a no_race
// contract is the kernel's (spec §RESOURCE-CONTRACT): it excludes the
// shared and atom effects whatever their arguments, so even an atomic
// operation authorized by a consumed location capability is rejected at
// the contract, while a row of user effects alone is admitted.
func TestCheckSyncCoreAtomicContracts(t *testing.T) {
	valid := []byte("module example::sync where\n  effect Atom { act : 1 cap<L> -> Int }\n  total fn run (1 loc : cap<L>) : Int ! {Atom}\n    no_race\n    = perform act(loc)\n")
	report, code := checkSync(domainInput{Sources: []Source{{Path: "sync.hi", Data: valid, Hash: hash.Bytes(valid)}}})
	if code != ExitOK || len(report.Findings) != 0 {
		t.Fatalf("valid no_race contract failed sync domain: %+v", report.Findings)
	}
	invalid := []byte("module example::sync where\n  effect Atom { act : 1 cap<L> -> Int }\n  total fn run (1 loc : cap<L>) : Int ! {Atom, atom<L>}\n    no_race\n    = perform act(loc)\n")
	report, code = checkSync(domainInput{Sources: []Source{{Path: "sync_bad.hi", Data: invalid, Hash: hash.Bytes(invalid)}}})
	if code == ExitOK || len(report.Findings) != 1 || report.Findings[0].Code != "E.SYNC.ELABORATE" ||
		!strings.Contains(report.Findings[0].Message, "no_race: run performs atom<L>") || report.Findings[0].Span.Line != 4 {
		t.Fatalf("atom effect under no_race: exit %d, %+v", code, report.Findings)
	}
}
