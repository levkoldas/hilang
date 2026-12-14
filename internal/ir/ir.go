// Package ir holds the vocabulary shared by every layer of the pipeline:
// the IR layer a module is in, the content-addressed module handed between
// passes, source spans, multiplicities and grade operators. The layers'
// data structures live with their implementations (IMPLEMENTABLE-SPEC.md
// §4.2): SURF is syntax.File, CORE and ELAB are core.ModuleData and
// core.Term, MIR and LIR are backend.Module and backend.Function, and OBJ
// is the ELF or Wasm image codegen emits.
package ir

import "hilang/internal/hash"

// IRKind is the layer of a module in the lowering chain.
type IRKind uint8

const (
	SURF IRKind = iota
	CORE
	ELAB
	MIR
	LIR
	OBJ
)

func (k IRKind) String() string {
	return [...]string{"SURF", "CORE", "ELAB", "MIR", "LIR", "OBJ"}[k]
}

// NodeID identifies a CORE term node.
type NodeID uint64

// Span is a byte range of a source file, identified by its content hash.
type Span struct {
	File hash.Hash
	Lo   uint32
	Hi   uint32
}

// Mult is a quantitative multiplicity.
type Mult uint8

const (
	Erased Mult = iota
	Linear
	Unrestricted
)

// GradeOp is the operator of a grade expression.
type GradeOp uint8

const (
	GZero GradeOp = iota
	GOne
	GInf
	GAdd
	GMul
	GCeil
	GMin
	GMax
	GVar
)

// Module is the unit passed between passes: a payload in one IR layer and
// its content address (hash.Bytes of Data).
type Module struct {
	IR   IRKind
	Data []byte
	Hash hash.Hash
}
