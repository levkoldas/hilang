package toolkit

import (
	"strings"
	"testing"

	"hilang/internal/hash"
)

func TestDomainSuiteInventory(t *testing.T) {
	if got := len(foundationalDomainChecks()) + len(domainTools); got != 52 {
		t.Fatalf("domain suites = %d, want 52", got)
	}
	seen := make(map[string]bool)
	for _, suite := range foundationalDomainChecks() {
		if seen[suite.name] {
			t.Fatalf("duplicate domain suite %q", suite.name)
		}
		seen[suite.name] = true
	}
	for _, tool := range domainTools {
		if seen[tool.Name] {
			t.Fatalf("duplicate domain suite %q", tool.Name)
		}
		seen[tool.Name] = true
	}
}

func TestCheckZKFailsOnInvalidCertificate(t *testing.T) {
	in := domainInput{
		Sources: []Source{{Path: "zk.hi"}},
		Infos: []SourceInfo{{Module: "example::zk", Decls: []DeclInfo{{
			Kind: "theorem", Name: "",
		}}}},
	}
	report, code := checkZK(in)
	if code == ExitOK {
		t.Fatalf("expected ZK verification failure, got %+v", report)
	}
	if report.Metrics["failed"] != 1 {
		t.Fatalf("expected one failed certificate, got %+v", report.Metrics)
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

func TestCheckLineageSourceImportCycle(t *testing.T) {
	in := domainInput{
		Ctx:     &Context{Flags: newFlags(nil), Dir: t.TempDir()},
		Sources: []Source{{Path: "a.hi"}, {Path: "b.hi"}},
		Infos: []SourceInfo{
			{Module: "example::a", Imports: []string{"example::b"}},
			{Module: "example::b", Imports: []string{"example::a"}},
		},
	}
	report, code := checkLineage(in)
	if code == ExitOK {
		t.Fatalf("import cycle was not rejected: %+v", report.Metrics)
	}
	if report.Metrics["sourceEdges"] != 2 || report.Metrics["cycles"] == 0 {
		t.Fatalf("unexpected lineage metrics: %+v", report.Metrics)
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
// contract is the kernel's: an atomic operation authorized by a location
// capability the function consumes exactly once is admitted, and an atom
// effect without any location capability is rejected at the contract.
func TestCheckSyncCoreAtomicContracts(t *testing.T) {
	valid := []byte("module example::sync where\n  effect Atom { act : 1 cap<L> -> Int }\n  total fn run (1 loc : cap<L>) : Int ! {Atom, atom<L>}\n    no_race\n    = perform act(loc)\n")
	report, code := checkSync(domainInput{Sources: []Source{{Path: "sync.hi", Data: valid, Hash: hash.Bytes(valid)}}})
	if code != ExitOK || len(report.Findings) != 0 {
		t.Fatalf("valid no_race contract failed sync domain: %+v", report.Findings)
	}
	invalid := []byte("module example::sync where\n  effect Atom { act : Int -> Int }\n  total fn run : Int ! {Atom, atom<L>}\n    no_race\n    = perform act(0)\n")
	report, code = checkSync(domainInput{Sources: []Source{{Path: "sync_bad.hi", Data: invalid, Hash: hash.Bytes(invalid)}}})
	if code == ExitOK || len(report.Findings) != 1 || report.Findings[0].Code != "E.SYNC.ELABORATE" ||
		!strings.Contains(report.Findings[0].Message, "atom effect without a location capability can race") || report.Findings[0].Span.Line != 4 {
		t.Fatalf("atom effect without a location capability: exit %d, %+v", code, report.Findings)
	}
}
