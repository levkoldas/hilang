package compiler

import (
	"sort"

	"hilang/internal/cbor"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// monitorEntry is one checkable contract monitor. Formula is retained so the
// runtime monitor can evaluate the original predicate; FormulaHash is the
// content address used by the artifact manifest.
type monitorEntry struct {
	Function    string
	Qualifier   string
	Span        ir.Span
	Formula     string
	FormulaHash hash.Hash
	Hash        hash.Hash
}

// monitorSet is the deterministic monitor program derived from every
// requires/ensures clause in the parsed module. It is produced before core
// elaboration so the implementation is always compiled against its contracts.
type monitorSet struct {
	Version uint64
	Source  hash.Hash
	Entries []monitorEntry
	Program []monitorInstr
}

// monitorInstr is a monitor program instruction. CHECK_REQUIRES and
// CHECK_ENSURES name the phase at which a formula must hold; the runtime
// monitor traps through hi_trap when the referenced formula is false.
type monitorInstr struct {
	Op      string
	Program string
	Formula hash.Hash
}

func buildMonitors(f *syntax.File) monitorSet {
	entries := make([]monitorEntry, 0)
	var walk func(syntax.Decl, string)
	walk = func(d syntax.Decl, prefix string) {
		name := d.Name
		if name == "" {
			name = d.Kind.String()
		}
		qualified := name
		if prefix != "" {
			qualified = prefix + "." + name
		}
		for _, c := range d.Contracts {
			var phase string
			switch c.Kind {
			case syntax.ContractRequires:
				phase = "requires"
			case syntax.ContractEnsures:
				phase = "ensures"
			default:
				continue
			}
			if c.Pred == nil {
				continue
			}
			formula := c.Pred.String()
			entry := monitorEntry{
				Function:    qualified,
				Qualifier:   phase,
				Span:        c.Span,
				Formula:     formula,
				FormulaHash: hash.Bytes([]byte(formula)),
			}
			entry.Hash = hash.From(map[string]any{
				"function": qualified,
				"phase":    phase,
				"span":     c.Span,
				"formula":  formula,
			})
			entries = append(entries, entry)
		}
		for _, child := range d.Where {
			walk(child, qualified)
		}
	}
	for _, decl := range f.Decls {
		walk(decl, "")
	}

	sort.Slice(entries, func(i, j int) bool {
		a, b := entries[i], entries[j]
		if a.Function != b.Function {
			return a.Function < b.Function
		}
		if a.Qualifier != b.Qualifier {
			return a.Qualifier < b.Qualifier
		}
		if a.FormulaHash != b.FormulaHash {
			return a.FormulaHash.String() < b.FormulaHash.String()
		}
		return a.Hash.String() < b.Hash.String()
	})

	program := make([]monitorInstr, 0, len(entries)*2)
	for _, e := range entries {
		op := "CHECK_ENSURES"
		if e.Qualifier == "requires" {
			op = "CHECK_REQUIRES"
		}
		program = append(program, monitorInstr{Op: op, Program: e.Function, Formula: e.FormulaHash})
	}
	// A deterministic terminator makes the program self-delimiting.
	program = append(program, monitorInstr{Op: "END", Program: "", Formula: hash.Hash{}})

	return monitorSet{
		Version: 1,
		Source:  f.FileHash,
		Entries: entries,
		Program: program,
	}
}

func (m monitorSet) bytes() []byte {
	return cbor.Encode(m)
}

func (m monitorSet) hash() hash.Hash {
	return hash.Bytes(m.bytes())
}
