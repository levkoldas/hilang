package verify

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"hilang/internal/compiler"
	"hilang/internal/hash"
	"hilang/pkg/manifest"
)

// ReleaseSummary summarizes a built and verified release bundle.
type ReleaseSummary struct {
	Version      string              `json:"version"`
	Target       string              `json:"target"`
	BuiltAt      string              `json:"built_at"`
	ToolCount    int                 `json:"tool_count"`
	StdFileCount int                 `json:"std_file_count"`
	Reproducible bool                `json:"reproducible"`
	ReproChecks  []ToolReproCheck    `json:"repro_checks"`
	Subjects     []ReleaseSubject    `json:"subjects"`
}

// ToolReproCheck records a byte-identical rebuild check across GOMAXPROCS.
type ToolReproCheck struct {
	Tool       string `json:"tool"`
	SHA256     string `json:"sha256"`
	BLAKE2b256 string `json:"blake2b256"`
	Identical  bool   `json:"identical"`
}

// ReleaseSubject is one hashed file inside the release bundle.
type ReleaseSubject struct {
	Path       string `json:"path"`
	Bytes      int64  `json:"bytes"`
	SHA256     string `json:"sha256"`
	BLAKE2b256 string `json:"blake2b256"`
}

type cdxBOM struct {
	BOMFormat   string         `json:"bomFormat"`
	SpecVersion string         `json:"specVersion"`
	Version     int            `json:"version"`
	Metadata    cdxMetadata    `json:"metadata"`
	Components  []cdxComponent `json:"components"`
}

type cdxMetadata struct {
	Timestamp string       `json:"timestamp"`
	Component cdxComponent `json:"component"`
}

type cdxComponent struct {
	Type    string    `json:"type"`
	Name    string    `json:"name"`
	Version string    `json:"version"`
	Purl    string    `json:"purl,omitempty"`
	Hashes  []cdxHash `json:"hashes,omitempty"`
}

type cdxHash struct {
	Alg     string `json:"alg"`
	Content string `json:"content"`
}

type slsaStatement struct {
	Type          string        `json:"_type"`
	Subject       []slsaSubject `json:"subject"`
	PredicateType string        `json:"predicateType"`
	Predicate     slsaPredicate `json:"predicate"`
}

type slsaSubject struct {
	Name   string            `json:"name"`
	Digest map[string]string `json:"digest"`
}

type slsaPredicate struct {
	BuildDefinition slsaBuildDef    `json:"buildDefinition"`
	RunDetails      slsaRunDetails  `json:"runDetails"`
}

type slsaBuildDef struct {
	BuildType            string            `json:"buildType"`
	ExternalParameters   map[string]any    `json:"externalParameters"`
	InternalParameters   map[string]any    `json:"internalParameters"`
	ResolvedDependencies []slsaResource    `json:"resolvedDependencies"`
}

type slsaResource struct {
	URI    string            `json:"uri"`
	Digest map[string]string `json:"digest,omitempty"`
}

type slsaRunDetails struct {
	Builder  map[string]any `json:"builder"`
	Metadata map[string]any `json:"metadata"`
}

// DiscoverTools returns the sorted list of all cmd/hi* tool names in repoRoot.
func DiscoverTools(repoRoot string) ([]string, error) {
	entries, err := os.ReadDir(filepath.Join(repoRoot, "cmd"))
	if err != nil {
		return nil, err
	}
	var tools []string
	for _, e := range entries {
		if e.IsDir() && strings.HasPrefix(e.Name(), "hi") {
			tools = append(tools, e.Name())
		}
	}
	sort.Strings(tools)
	if len(tools) == 0 {
		return nil, errors.New("no cmd/hi* tools found")
	}
	return tools, nil
}

// BuildReleaseBundle builds a reproducible release bundle in outDir containing:
//   - bin/hi* (all 55 host binaries built with -trimpath -buildvcs=false -ldflags="-s -w -buildid=")
//   - std/*.hi + std-manifest.json
//   - freestanding/uart.{elf,bin,hex} (strictly verified & emulator-tested x86-64 freestanding artifacts)
//   - repro-report.json (GOMAXPROCS=1 vs 4 byte-identity proof on core binaries)
//   - sbom.cdx.json (CycloneDX 1.5 SBOM of go.mod + external toolchain)
//   - provenance.slsa.json (SLSA v1.1 in-toto attestation covering every artifact)
//   - SHA256SUMS and BLAKE2BSUMS
func BuildReleaseBundle(repoRoot, outDir string) (ReleaseSummary, error) {
	absRoot, err := filepath.Abs(repoRoot)
	if err != nil {
		return ReleaseSummary{}, err
	}
	absOut, err := filepath.Abs(outDir)
	if err != nil {
		return ReleaseSummary{}, err
	}
	if err := os.RemoveAll(absOut); err != nil {
		return ReleaseSummary{}, err
	}
	binDir := filepath.Join(absOut, "bin")
	stdDir := filepath.Join(absOut, "std")
	freeDir := filepath.Join(absOut, "freestanding")
	for _, d := range []string{binDir, stdDir, freeDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return ReleaseSummary{}, err
		}
	}

	tools, err := DiscoverTools(absRoot)
	if err != nil {
		return ReleaseSummary{}, err
	}

	// Build all 55 host tools in a single reproducible go build invocation.
	goBuild := func(destDir string, procs int, pkgs ...string) error {
		args := append([]string{"build", "-trimpath", "-buildvcs=false", "-ldflags=-s -w -buildid=", "-o", destDir + string(filepath.Separator)}, pkgs...)
		cmd := exec.Command("go", args...)
		cmd.Dir = absRoot
		cmd.Env = append(os.Environ(), "CGO_ENABLED=0", fmt.Sprintf("GOMAXPROCS=%d", procs))
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("go build %v: %w: %s", pkgs, err, strings.TrimSpace(string(out)))
		}
		return nil
	}
	if err := goBuild(binDir, runtime.NumCPU(), "./cmd/..."); err != nil {
		return ReleaseSummary{}, err
	}

	// Reproducibility verification across GOMAXPROCS=1 vs GOMAXPROCS=4 on key binaries.
	reproDir1, err := os.MkdirTemp("", "hilang-repro-1-")
	if err != nil {
		return ReleaseSummary{}, err
	}
	defer os.RemoveAll(reproDir1)
	reproDir4, err := os.MkdirTemp("", "hilang-repro-4-")
	if err != nil {
		return ReleaseSummary{}, err
	}
	defer os.RemoveAll(reproDir4)

	reproTargets := []string{"hic", "himanifest", "hitest"}
	reproPkgs := make([]string, len(reproTargets))
	for i, name := range reproTargets {
		reproPkgs[i] = "./cmd/" + name
	}
	if err := goBuild(reproDir1, 1, reproPkgs...); err != nil {
		return ReleaseSummary{}, err
	}
	if err := goBuild(reproDir4, 4, reproPkgs...); err != nil {
		return ReleaseSummary{}, err
	}

	var reproChecks []ToolReproCheck
	allRepro := true
	for _, name := range reproTargets {
		b1, err := os.ReadFile(filepath.Join(reproDir1, name))
		if err != nil {
			return ReleaseSummary{}, err
		}
		b4, err := os.ReadFile(filepath.Join(reproDir4, name))
		if err != nil {
			return ReleaseSummary{}, err
		}
		bMain, err := os.ReadFile(filepath.Join(binDir, name))
		if err != nil {
			return ReleaseSummary{}, err
		}
		id := ByteIdentical(b1, b4).OK && ByteIdentical(b1, bMain).OK
		if !id {
			allRepro = false
		}
		reproChecks = append(reproChecks, ToolReproCheck{
			Tool:       name,
			SHA256:     sha256Hex(b1),
			BLAKE2b256: hash.Bytes(b1).String(),
			Identical:  id,
		})
	}
	if !allRepro {
		return ReleaseSummary{}, fmt.Errorf("release build failed reproducibility gate: %+v", reproChecks)
	}

	// Bundle std/ library files with content digests.
	var stdSubjects []ReleaseSubject
	srcStd := filepath.Join(absRoot, "std")
	if err := filepath.WalkDir(srcStd, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(d.Name(), ".hi") {
			return err
		}
		rel, err := filepath.Rel(srcStd, path)
		if err != nil {
			return err
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		dst := filepath.Join(stdDir, rel)
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(dst, raw, 0o644); err != nil {
			return err
		}
		stdSubjects = append(stdSubjects, ReleaseSubject{
			Path:       filepath.ToSlash(filepath.Join("std", rel)),
			Bytes:      int64(len(raw)),
			SHA256:     sha256Hex(raw),
			BLAKE2b256: hash.Bytes(raw).String(),
		})
		return nil
	}); err != nil {
		return ReleaseSummary{}, err
	}
	sort.Slice(stdSubjects, func(i, j int) bool { return stdSubjects[i].Path < stdSubjects[j].Path })
	if err := writeJSON(filepath.Join(absOut, "std-manifest.json"), map[string]any{
		"version": compiler.Version,
		"files":   stdSubjects,
	}); err != nil {
		return ReleaseSummary{}, err
	}

	// Build and strictly verify x86-64 freestanding artifacts (.elf, .bin, .hex).
	freeSrc := []byte(`module release::uart where
  fn main : Int =
    let u = print_string "hilang-freestanding-ok\n" in
    0
`)
	freeELF, _, err := compiler.Compile(freeSrc, compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Solver: "both", Strict: true, SourcePath: "uart.hi",
	})
	if err != nil {
		return ReleaseSummary{}, fmt.Errorf("release freestanding elf: %w", err)
	}
	if _, vrep := manifest.VerifyArtifactWithOptions(freeELF, manifest.VerifyOptions{Strict: true}); !vrep.Valid {
		return ReleaseSummary{}, fmt.Errorf("release freestanding elf failed strict manifest verification: %v", vrep.Failures)
	}
	if out, err := RunFreestandingX86(freeELF); err != nil || out.Exit != 0 || out.Stdout != "hilang-freestanding-ok\n" {
		return ReleaseSummary{}, fmt.Errorf("release freestanding elf emulator check failed: %v (%+v)", err, out)
	}
	freeBin, _, err := compiler.Compile(freeSrc, compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Image: "bin", Solver: "both", Strict: true, SourcePath: "uart.hi",
	})
	if err != nil {
		return ReleaseSummary{}, fmt.Errorf("release freestanding bin: %w", err)
	}
	freeHex, _, err := compiler.Compile(freeSrc, compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Image: "hex", Solver: "both", Strict: true, SourcePath: "uart.hi",
	})
	if err != nil {
		return ReleaseSummary{}, fmt.Errorf("release freestanding hex: %w", err)
	}
	for name, data := range map[string][]byte{
		"uart.elf": freeELF,
		"uart.bin": freeBin,
		"uart.hex": freeHex,
	} {
		if err := os.WriteFile(filepath.Join(freeDir, name), data, 0o644); err != nil {
			return ReleaseSummary{}, err
		}
	}

	builtAt := time.Now().UTC().Format(time.RFC3339)
	if err := writeJSON(filepath.Join(absOut, "repro-report.json"), map[string]any{
		"version":      compiler.Version,
		"built_at":     builtAt,
		"reproducible": allRepro,
		"checks":       reproChecks,
	}); err != nil {
		return ReleaseSummary{}, err
	}

	// Generate CycloneDX 1.5 SBOM from go.mod + host external toolchains.
	bom, deps, err := buildCycloneDX(absRoot, builtAt)
	if err != nil {
		return ReleaseSummary{}, err
	}
	if err := writeJSON(filepath.Join(absOut, "sbom.cdx.json"), bom); err != nil {
		return ReleaseSummary{}, err
	}

	// Collect subjects (everything except checksum files & provenance itself).
	subjects, err := collectBundleSubjects(absOut)
	if err != nil {
		return ReleaseSummary{}, err
	}

	// Generate SLSA v1.1 in-toto provenance attestation.
	host, _ := HostTriple()
	var slsaSubs []slsaSubject
	for _, s := range subjects {
		slsaSubs = append(slsaSubs, slsaSubject{
			Name:   s.Path,
			Digest: map[string]string{"sha256": s.SHA256, "blake2b256": s.BLAKE2b256},
		})
	}
	prov := slsaStatement{
		Type:          "https://in-toto.io/Statement/v1",
		Subject:       slsaSubs,
		PredicateType: "https://slsa.dev/provenance/v1",
		Predicate: slsaPredicate{
			BuildDefinition: slsaBuildDef{
				BuildType: "https://hilang.org/release-bundle/v1",
				ExternalParameters: map[string]any{
					"version": compiler.Version,
					"target":  host,
					"tools":   len(tools),
				},
				InternalParameters: map[string]any{
					"goVersion":  runtime.Version(),
					"cgoEnabled": false,
					"trimpath":   true,
					"buildvcs":   false,
				},
				ResolvedDependencies: deps,
			},
			RunDetails: slsaRunDetails{
				Builder: map[string]any{
					"id":      "https://hilang.org/builder/hibuild@" + compiler.Version,
					"version": map[string]string{"go": runtime.Version(), "hilang": compiler.Version},
				},
				Metadata: map[string]any{
					"startedOn":  builtAt,
					"finishedOn": time.Now().UTC().Format(time.RFC3339),
				},
			},
		},
	}
	if err := writeJSON(filepath.Join(absOut, "provenance.slsa.json"), prov); err != nil {
		return ReleaseSummary{}, err
	}

	// Write SHA256SUMS and BLAKE2BSUMS covering every artifact including provenance.
	allSubjects, err := collectBundleSubjects(absOut)
	if err != nil {
		return ReleaseSummary{}, err
	}
	var shaLines, b2Lines strings.Builder
	for _, s := range allSubjects {
		fmt.Fprintf(&shaLines, "%s  %s\n", s.SHA256, s.Path)
		fmt.Fprintf(&b2Lines, "%s  %s\n", s.BLAKE2b256, s.Path)
	}
	if err := os.WriteFile(filepath.Join(absOut, "SHA256SUMS"), []byte(shaLines.String()), 0o644); err != nil {
		return ReleaseSummary{}, err
	}
	if err := os.WriteFile(filepath.Join(absOut, "BLAKE2BSUMS"), []byte(b2Lines.String()), 0o644); err != nil {
		return ReleaseSummary{}, err
	}

	return ReleaseSummary{
		Version:      compiler.Version,
		Target:       host,
		BuiltAt:      builtAt,
		ToolCount:    len(tools),
		StdFileCount: len(stdSubjects),
		Reproducible: allRepro,
		ReproChecks:  reproChecks,
		Subjects:     allSubjects,
	}, nil
}

// VerifyReleaseBundle independently verifies checksums (SHA256SUMS & BLAKE2BSUMS),
// CycloneDX SBOM structure, SLSA v1.1 provenance subjects, reproducibility
// report, and strict manifest verification of bundled freestanding ELF artifacts.
func VerifyReleaseBundle(outDir string) error {
	absOut, err := filepath.Abs(outDir)
	if err != nil {
		return err
	}
	// 1. Verify SHA256SUMS and BLAKE2BSUMS against disk.
	if err := verifyChecksumFile(absOut, "SHA256SUMS", sha256Hex); err != nil {
		return err
	}
	if err := verifyChecksumFile(absOut, "BLAKE2BSUMS", func(b []byte) string { return hash.Bytes(b).String() }); err != nil {
		return err
	}
	// 2. Verify CycloneDX 1.5 SBOM.
	var bom cdxBOM
	if err := readJSON(filepath.Join(absOut, "sbom.cdx.json"), &bom); err != nil {
		return fmt.Errorf("sbom: %w", err)
	}
	if bom.BOMFormat != "CycloneDX" || bom.SpecVersion != "1.5" || len(bom.Components) == 0 {
		return fmt.Errorf("sbom: invalid CycloneDX 1.5 document (format=%q spec=%q components=%d)", bom.BOMFormat, bom.SpecVersion, len(bom.Components))
	}
	// 3. Verify SLSA v1.1 provenance against actual file digests.
	var prov slsaStatement
	if err := readJSON(filepath.Join(absOut, "provenance.slsa.json"), &prov); err != nil {
		return fmt.Errorf("provenance: %w", err)
	}
	if prov.Type != "https://in-toto.io/Statement/v1" || prov.PredicateType != "https://slsa.dev/provenance/v1" {
		return fmt.Errorf("provenance: unexpected statement/predicate type %q / %q", prov.Type, prov.PredicateType)
	}
	if len(prov.Subject) == 0 {
		return errors.New("provenance: empty subject list")
	}
	for _, s := range prov.Subject {
		raw, err := os.ReadFile(filepath.Join(absOut, filepath.FromSlash(s.Name)))
		if err != nil {
			return fmt.Errorf("provenance subject %s: %w", s.Name, err)
		}
		if got := sha256Hex(raw); got != s.Digest["sha256"] {
			return fmt.Errorf("provenance subject %s: sha256 mismatch (%s != %s)", s.Name, got, s.Digest["sha256"])
		}
		if got := hash.Bytes(raw).String(); got != s.Digest["blake2b256"] {
			return fmt.Errorf("provenance subject %s: blake2b256 mismatch (%s != %s)", s.Name, got, s.Digest["blake2b256"])
		}
	}
	// 4. Verify repro-report.json.
	var repro struct {
		Reproducible bool             `json:"reproducible"`
		Checks       []ToolReproCheck `json:"checks"`
	}
	if err := readJSON(filepath.Join(absOut, "repro-report.json"), &repro); err != nil {
		return fmt.Errorf("repro-report: %w", err)
	}
	if !repro.Reproducible || len(repro.Checks) == 0 {
		return errors.New("repro-report: release is not marked reproducible")
	}
	for _, c := range repro.Checks {
		if !c.Identical {
			return fmt.Errorf("repro-report: %s was not byte-identical", c.Tool)
		}
	}
	// 5. Strictly verify freestanding ELF manifest & run on emulator.
	freeELF, err := os.ReadFile(filepath.Join(absOut, "freestanding", "uart.elf"))
	if err != nil {
		return fmt.Errorf("freestanding elf: %w", err)
	}
	if _, vrep := manifest.VerifyArtifactWithOptions(freeELF, manifest.VerifyOptions{Strict: true}); !vrep.Valid {
		return fmt.Errorf("freestanding elf manifest verification failed: %v", vrep.Failures)
	}
	if out, err := RunFreestandingX86(freeELF); err != nil || out.Exit != 0 || out.Stdout != "hilang-freestanding-ok\n" {
		return fmt.Errorf("freestanding elf execution failed: %v (%+v)", err, out)
	}
	return nil
}

func verifyChecksumFile(root, name string, hashFn func([]byte) string) error {
	raw, err := os.ReadFile(filepath.Join(root, name))
	if err != nil {
		return err
	}
	count := 0
	sc := bufio.NewScanner(strings.NewReader(string(raw)))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 {
			return fmt.Errorf("%s: malformed line %q", name, line)
		}
		want, rel := parts[0], parts[1]
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			return fmt.Errorf("%s: %s: %w", name, rel, err)
		}
		if got := hashFn(data); got != want {
			return fmt.Errorf("%s: %s digest mismatch (%s != %s)", name, rel, got, want)
		}
		count++
	}
	if count == 0 {
		return fmt.Errorf("%s: empty checksum file", name)
	}
	return sc.Err()
}

func collectBundleSubjects(root string) ([]ReleaseSubject, error) {
	var subjects []ReleaseSubject
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		relSlash := filepath.ToSlash(rel)
		if relSlash == "SHA256SUMS" || relSlash == "BLAKE2BSUMS" {
			return nil
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		subjects = append(subjects, ReleaseSubject{
			Path:       relSlash,
			Bytes:      int64(len(raw)),
			SHA256:     sha256Hex(raw),
			BLAKE2b256: hash.Bytes(raw).String(),
		})
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Slice(subjects, func(i, j int) bool { return subjects[i].Path < subjects[j].Path })
	return subjects, nil
}

func buildCycloneDX(repoRoot, timestamp string) (cdxBOM, []slsaResource, error) {
	bom := cdxBOM{
		BOMFormat:   "CycloneDX",
		SpecVersion: "1.5",
		Version:     1,
		Metadata: cdxMetadata{
			Timestamp: timestamp,
			Component: cdxComponent{
				Type:    "application",
				Name:    "hilang-toolchain",
				Version: compiler.Version,
				Purl:    "pkg:golang/hilang@" + compiler.Version,
			},
		},
	}
	var deps []slsaResource
	// Parse go.mod dependencies.
	modRaw, err := os.ReadFile(filepath.Join(repoRoot, "go.mod"))
	if err != nil {
		return bom, nil, err
	}
	inRequire := false
	for _, rawLine := range strings.Split(string(modRaw), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "//") {
			continue
		}
		if strings.HasPrefix(line, "require (") {
			inRequire = true
			continue
		}
		if inRequire && line == ")" {
			inRequire = false
			continue
		}
		if inRequire || strings.HasPrefix(line, "require ") {
			fields := strings.Fields(strings.TrimPrefix(line, "require "))
			if len(fields) >= 2 {
				mod, ver := fields[0], fields[1]
				bom.Components = append(bom.Components, cdxComponent{
					Type:    "library",
					Name:    mod,
					Version: ver,
					Purl:    "pkg:golang/" + mod + "@" + ver,
				})
				deps = append(deps, slsaResource{URI: "pkg:golang/" + mod + "@" + ver})
			}
		}
	}
	// Record installed external toolchain binaries with SHA-256 digests.
	for _, tool := range []string{"go", "llc", "ld.lld", "node", "clang", "gcc", "rustc"} {
		p, err := exec.LookPath(tool)
		if err != nil {
			continue
		}
		resolved, err := filepath.EvalSymlinks(p)
		if err != nil {
			resolved = p
		}
		raw, err := os.ReadFile(resolved)
		if err != nil {
			continue
		}
		sum := sha256Hex(raw)
		ver := toolVersionString(tool)
		bom.Components = append(bom.Components, cdxComponent{
			Type:    "application",
			Name:    tool,
			Version: ver,
			Hashes:  []cdxHash{{Alg: "SHA-256", Content: sum}},
		})
		deps = append(deps, slsaResource{
			URI:    "file://" + resolved,
			Digest: map[string]string{"sha256": sum},
		})
	}
	return bom, deps, nil
}

func toolVersionString(tool string) string {
	arg := "--version"
	if tool == "go" {
		arg = "version"
	}
	out, err := exec.Command(tool, arg).CombinedOutput()
	if err != nil {
		return "unknown"
	}
	line, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	return line
}

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func readJSON(path string, out any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, out)
}
