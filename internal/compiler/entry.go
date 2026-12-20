package compiler

import (
	"hilang/internal/backend"
	"hilang/internal/core"
)

// checkEntry rejects a program whose entry the native entry ABI cannot
// call (backend.EntryShapeOf, choices.md C18): parameters other than Int
// or Nat arguments, or one Array String or List String. A module without a function body
// has no entry.
func checkEntry(md core.ModuleData) error {
	d := backend.EntryOf(md)
	if d == nil {
		return nil
	}
	_, err := backend.EntryShapeOf(d, md)
	return err
}
