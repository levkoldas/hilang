package compiler

import (
	"fmt"
	"strings"

	"hilang/internal/backend"
)

// machineValidation states how far the machine code of a native artifact
// is validated, for the manifest's machine_validation field: "proved" when
// every function's code (the custom backend's encoding, or llc's under
// --backend=llvm) was lifted and proved equal to its MIR (allocated, or
// before allocation for llc); "partial: …" naming each function not
// proved, with its reason; "none" when the artifact holds no machine code
// (--emit=llvm). complete reports whether nothing in the artifact's
// machine code is unproved, as --strict requires.
func machineValidation(cfg config, r *backend.Report) (status string, complete bool) {
	switch {
	case cfg.emit == "llvm":
		return "none: --emit=llvm writes LLVM IR, no machine code", true
	case len(r.MachineDecoded) == 0:
		return "proved", true
	}
	var b strings.Builder
	fmt.Fprintf(&b, "partial: %d of %d functions machine-proved; not proved:", len(r.MachineProved),
		len(r.MachineProved)+len(r.MachineDecoded))
	for i, gap := range r.MachineDecoded {
		if i > 0 {
			b.WriteByte(';')
		}
		fmt.Fprintf(&b, " %s (%s)", gap.Function, gap.Reason)
	}
	return b.String(), false
}

// machineDecodedNames lists the functions of r only decoded.
func machineDecodedNames(r *backend.Report) string {
	names := make([]string, len(r.MachineDecoded))
	for i, gap := range r.MachineDecoded {
		names[i] = gap.Function
	}
	return strings.Join(names, ",")
}
