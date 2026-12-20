package backend

import (
	"fmt"
	"math/bits"
	"strings"
)

// A build targets one exact machine (implementation.md A14): the
// architecture plus the instruction-set extensions of its CPU. The backend
// selects instructions for exactly those extensions at compile time; it
// never emits a run-time feature check or a fallback for a machine that
// lacks one.

// Feature is an instruction-set extension the backend selects code for.
// Only extensions some code-generation decision depends on are listed.
type Feature uint8

const (
	// x86-64
	FeaturePOPCNT Feature = iota // popcnt
	FeatureLZCNT                 // lzcnt
	FeatureBMI1                  // tzcnt, andn
	FeatureBMI2                  // shlx, sarx
	FeatureAVX2                  // 256-bit integer vectors
	// AArch64
	FeatureLSE  // ldaddal, casal, swpal (Armv8.1 large system extensions)
	FeatureCSSC // cnt, ctz on general registers (Armv8.9 common short sequence compression)
	// RISC-V
	FeatureZba    // sh1add, sh2add, sh3add
	FeatureZbb    // cpop, clz, ctz, andn
	FeatureZicond // czero.eqz, czero.nez
	// x86-64 control-flow enforcement (CET): with ibt every target of an
	// indirect branch starts with endbr64, and the ELF property claims
	// indirect-branch tracking; with shstk it claims shadow-stack
	// compatibility (every return matches its call).
	FeatureIBT
	FeatureSHSTK
	// RISC-V cache-block prefetch hints: prefetch.r (array_prefetch).
	FeatureZicbop
	// RISC-V vector extension 1.0 (RVV): vector-length-agnostic loops.
	FeatureV
	// Wasm threads (wasm32-wasi-threads, fixed by the triple): shared
	// memory imported from the host, the atomic wait and notify
	// instructions, spawn through wasi-threads' thread-spawn
	// (concurrency.go).
	FeatureThreads
	numFeatures
)

// Features is a set of Feature, one bit each.
type Features uint64

// Has reports whether f contains x.
func (f Features) Has(x Feature) bool { return f&(1<<x) != 0 }

func featureSet(xs ...Feature) Features {
	var f Features
	for _, x := range xs {
		f |= 1 << x
	}
	return f
}

var featureInfo = [numFeatures]struct {
	name string
	arch Target
	// cpuinfo is the token in /proc/cpuinfo announcing the feature: an
	// x86 "flags" word, an AArch64 "Features" word or a RISC-V "isa"
	// extension.
	cpuinfo string
}{
	FeaturePOPCNT: {"popcnt", X86_64, "popcnt"},
	FeatureLZCNT:  {"lzcnt", X86_64, "abm"},
	FeatureBMI1:   {"bmi1", X86_64, "bmi1"},
	FeatureBMI2:   {"bmi2", X86_64, "bmi2"},
	FeatureAVX2:   {"avx2", X86_64, "avx2"},
	FeatureLSE:    {"lse", AArch64, "atomics"},
	FeatureCSSC:   {"cssc", AArch64, "cssc"},
	FeatureZba:    {"zba", RISCV64, "zba"},
	FeatureZbb:    {"zbb", RISCV64, "zbb"},
	FeatureZicond: {"zicond", RISCV64, "zicond"},
	FeatureIBT:    {"ibt", X86_64, "ibt"},
	FeatureSHSTK:  {"shstk", X86_64, "user_shstk"},
	FeatureZicbop: {"zicbop", RISCV64, "zicbop"},
	FeatureV:      {"v", RISCV64, "v"},
	// No CPU announces it: the triple does (FixedFeatures).
	FeatureThreads: {"threads", WASM32, ""},
}

// cetFeatures are the x86-64 control-flow enforcement features: they
// change what the ELF property claims, not the micro-architecture level.
var cetFeatures = featureSet(FeatureIBT, FeatureSHSTK)

// cpuLevels are the named CPUs --target-cpu accepts besides native: the
// published architecture levels, as far as the features above go
// (x86-64 psABI micro-architecture levels; Armv8.x; RISC-V RVA profiles).
var cpuLevels = []struct {
	name     string
	arch     Target
	features Features
}{
	{"x86-64", X86_64, 0},
	{"x86-64-v2", X86_64, featureSet(FeaturePOPCNT)},
	{"x86-64-v3", X86_64, featureSet(FeaturePOPCNT, FeatureLZCNT, FeatureBMI1, FeatureBMI2, FeatureAVX2)},
	{"armv8-a", AArch64, 0},
	{"armv8.1-a", AArch64, featureSet(FeatureLSE)},
	{"armv8.9-a", AArch64, featureSet(FeatureLSE, FeatureCSSC)},
	{"rv64gc", RISCV64, 0},
	{"rva22u64", RISCV64, featureSet(FeatureZba, FeatureZbb, FeatureZicbop)},
	// RVA23U64 makes V mandatory (RVA23 Profiles §3.1.1.2); RVA22U64 does not.
	{"rva23u64", RISCV64, featureSet(FeatureZba, FeatureZbb, FeatureZicond, FeatureZicbop, FeatureV)},
}

// HasCPU reports whether targets of t take a CPU: Wasm and eBPF fix their
// instruction set in the triple (FixedFeatures).
func HasCPU(t Target) bool { return t == X86_64 || t == AArch64 || t == RISCV64 }

// FixedFeatures is the instruction set the triple of a target without a
// CPU choice fixes: wasm32-wasi-threads has the threads proposal.
func FixedFeatures(triple string) Features {
	if triple == "wasm32-wasi-threads" {
		return featureSet(FeatureThreads)
	}
	return 0
}

// archFeatures is every feature of t.
func archFeatures(t Target) Features {
	var f Features
	for x := Feature(0); x < numFeatures; x++ {
		if featureInfo[x].arch == t {
			f |= 1 << x
		}
	}
	return f
}

// Names lists the features of f in catalogue order.
func (f Features) Names() []string {
	return f.appendNames(make([]string, 0, bits.OnesCount64(uint64(f))))
}

func (f Features) appendNames(names []string) []string {
	for mask := f & (1<<numFeatures - 1); mask != 0; mask &= mask - 1 {
		names = append(names, featureInfo[bits.TrailingZeros64(uint64(mask))].name)
	}
	return names
}

func (f Features) String() string {
	var names [numFeatures]string
	return strings.Join(f.appendNames(names[:0]), ",")
}

// ParseCPU resolves a --target-cpu specification for architecture t: a base
// CPU — "native" or a level from cpuLevels — followed by comma-separated
// "+feature" or "-feature" edits. native is called for "native" and
// returns the host's features.
func ParseCPU(t Target, spec string, native func() (Features, error)) (Features, error) {
	if !HasCPU(t) {
		return 0, fmt.Errorf("target %s has no CPU choice: its instruction set is fixed by the triple", t)
	}
	base, edits, more := strings.Cut(spec, ",")
	var f Features
	switch base {
	case "native":
		host, err := native()
		if err != nil {
			return 0, err
		}
		f = host & archFeatures(t)
	default:
		found := false
		for _, l := range cpuLevels {
			if l.arch == t && l.name == base {
				f, found = l.features, true
				break
			}
		}
		if !found {
			var names []string
			for _, l := range cpuLevels {
				if l.arch == t {
					names = append(names, l.name)
				}
			}
			return 0, fmt.Errorf("unknown %s CPU %q (want native or one of %s)", t, base, strings.Join(names, ", "))
		}
	}
	for more {
		var edit string
		edit, edits, more = strings.Cut(edits, ",")
		if len(edit) < 2 || (edit[0] != '+' && edit[0] != '-') {
			return 0, fmt.Errorf("CPU feature edit %q must be +feature or -feature", edit)
		}
		x, err := lookupFeature(t, edit[1:])
		if err != nil {
			return 0, err
		}
		if edit[0] == '+' {
			f |= 1 << x
		} else {
			f &^= 1 << x
		}
	}
	return f, nil
}

func lookupFeature(t Target, name string) (Feature, error) {
	for x := Feature(0); x < numFeatures; x++ {
		if featureInfo[x].arch == t && featureInfo[x].name == name {
			return x, nil
		}
	}
	return 0, fmt.Errorf("unknown %s CPU feature %q (known: %s)", t, name, strings.Join(archFeatures(t).Names(), ", "))
}

// CPUInfoFeatures reads the features of architecture t from the text of
// Linux's /proc/cpuinfo. A feature counts only when every processor listed
// has it, so a build for a heterogeneous machine runs on all its cores.
func CPUInfoFeatures(t Target, cpuinfo string) (Features, error) {
	var key string
	switch t {
	case X86_64:
		key = "flags"
	case AArch64:
		key = "Features"
	case RISCV64:
		key = "isa"
	default:
		return 0, fmt.Errorf("target %s has no CPU choice", t)
	}
	f := archFeatures(t)
	var previous string
	seen := false
	for {
		// Skip unrelated lines in bulk. Only the first occurrence of key
		// on a line can be the field name.
		at := strings.Index(cpuinfo, key)
		if at < 0 {
			break
		}
		start := strings.LastIndexByte(cpuinfo[:at], '\n') + 1
		leading := cpuinfo[start:at]
		tail, next, _ := strings.Cut(cpuinfo[at+len(key):], "\n")
		cpuinfo = next
		spacing, value, ok := strings.Cut(tail, ":")
		if !ok || strings.TrimSpace(leading) != "" || strings.TrimSpace(spacing) != "" {
			continue
		}
		if seen && value == previous {
			continue
		}
		seen, previous = true, value

		var cpu Features
		if t == RISCV64 {
			// The base and its single-letter extensions (v among them)
			// precede the first underscore; multi-letter ones follow.
			base, extensions, _ := strings.Cut(strings.ToLower(strings.TrimSpace(value)), "_")
			if letters, ok := strings.CutPrefix(base, "rv64"); ok {
				for _, c := range letters {
					cpu |= cpuInfoMasks[string(c)]
				}
			}
			for word := range strings.SplitSeq(extensions, "_") {
				cpu |= cpuInfoMasks[word]
			}
		} else {
			for word := range strings.FieldsSeq(value) {
				cpu |= cpuInfoMasks[word]
				if cpu&f == f {
					break
				}
			}
		}
		f &= cpu
		if f == 0 {
			break
		}
	}
	if !seen {
		return 0, fmt.Errorf("/proc/cpuinfo has no %q line for %s", key, t)
	}
	return f, nil
}

var cpuInfoMasks = func() map[string]Features {
	m := make(map[string]Features, numFeatures)
	for x, info := range featureInfo {
		if info.cpuinfo != "" {
			m[info.cpuinfo] |= 1 << x
		}
	}
	return m
}()

// X86ISALevel is the x86-64 micro-architecture level (1 for the baseline,
// up to 3) the features of f require, as recorded in the ELF property
// GNU_PROPERTY_X86_ISA_1_NEEDED.
func X86ISALevel(f Features) int {
	f &^= cetFeatures
	level := 1
	for _, l := range cpuLevels {
		if l.arch != X86_64 {
			continue
		}
		if f&^l.features == 0 {
			return level
		}
		level++
	}
	panic(fmt.Sprintf("backend: x86-64 features %s exceed every level", f))
}
