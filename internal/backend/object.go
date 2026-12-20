package backend

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Object is the relocatable result of compiling one module: the machine
// code of its functions, its read-only constants, and the relocations that
// tie the two together and name what the module uses from other objects.
// internal/codegen turns it into an ELF relocatable object or, through
// internal/link, into an executable.
type Object struct {
	Target Target
	// Entry names the function the program starts in; it is empty for a
	// library object (separate compilation of an imported module).
	Entry string
	// Exports are the functions other objects call (separate.go).
	Exports []string
	// Interrupts are the interrupt handlers, by vector (freestanding.go).
	Interrupts []Interrupt
	// BPF is an eBPF program's section, license and maps (Module.BPF).
	BPF *BPFProgram
	// Text is the machine code (Wasm and eBPF: the whole module image). The
	// bytes a relocation covers hold zero until it is applied.
	Text []byte
	// Funcs locates every function in Text, in layout order.
	Funcs []FuncMap
	// Rodata is the constant pool; DataSyms name its items.
	Rodata   []byte
	DataSyms []DataSym
	// Bss is the size of the zero-initialized writable data (the static
	// standard-output buffer); BssSyms name its items, at offsets from its
	// start.
	Bss     int
	BssSyms []DataSym
	// Relocs are the references the encoder could not resolve itself:
	// every constant-pool address and every call into another object.
	Relocs []Reloc
	// Lines maps code offsets to the source spans of the CORE terms the
	// code came from, in increasing offset order; Spans is the span table
	// they index (span i is Spans[i-1]). Debug describes each function in
	// Funcs order.
	Lines []LineRow
	Spans []ir.Span
	Debug []FuncDebug
}

// DataSym is one constant-pool item: Size bytes at Offset in Rodata.
type DataSym struct {
	Name   string
	Offset int
	Size   int
}

// LineRow says that the code from Offset on comes from source span Span
// (an index into the module's span table, Module.Spans). Within a
// function's encoding, scope is the inlined call the code came through
// (Inst.scope).
type LineRow struct {
	Offset int
	Span   int32
	scope  int32
}

// RelocKind is the ELF relocation a Reloc is written as. Every kind the
// encoders produce is PC-relative, so an executable needs no load-time
// relocation and runs at any address (static PIE).
type RelocKind uint8

const (
	// RelocX86PC32 is R_X86_64_PC32: the rip-relative disp32 of a lea.
	RelocX86PC32 RelocKind = iota + 1
	// RelocX86PLT32 is R_X86_64_PLT32: the rel32 of a call.
	RelocX86PLT32
	// RelocA64AdrPage is R_AARCH64_ADR_PREL_PG_HI21 (adrp) and
	// RelocA64AddLo12 R_AARCH64_ADD_ABS_LO12_NC (the add after it).
	RelocA64AdrPage
	RelocA64AddLo12
	// RelocA64Call26 is R_AARCH64_CALL26 (bl).
	RelocA64Call26
	// RelocRVPCRelHi20 is R_RISCV_PCREL_HI20 (auipc); RelocRVPCRelLo12I is
	// R_RISCV_PCREL_LO12_I (the addi after it), whose Symbol is the auipc
	// it pairs with, named by its offset (PairLabel).
	RelocRVPCRelHi20
	RelocRVPCRelLo12I
	// RelocRVCallPLT is R_RISCV_CALL_PLT (an auipc+jalr pair).
	RelocRVCallPLT
	// RelocBPF64 is R_BPF_64_64: the 64-bit immediate of an lddw that
	// loads a map, which the loader replaces with the map.
	RelocBPF64
)

// Reloc is one unresolved reference at byte Offset of Text: the target is
// Symbol plus Addend.
type Reloc struct {
	Offset int
	Kind   RelocKind
	Symbol string
	Addend int64
}

// PairLabel is the local label a RISC-V PCREL_LO12 relocation names: the
// auipc at text offset at.
func PairLabel(at int) string {
	return ".Lpcrel_hi" + hex.EncodeToString(binary.BigEndian.AppendUint32(nil, uint32(at)))
}

// rodataPool collects a module's read-only constants. Items are keyed by
// content, so equal literals share one copy and an item's name does not
// depend on the order functions are lowered in.
type rodataPool struct {
	bytes []byte
	syms  []DataSym
	index map[string]int // symbol name → syms index
	// bss are the zero-initialized writable items, at offsets from the
	// start of the writable data, which follows the constants (aligned to
	// a word) wherever one address space holds both (Wasm, the
	// interpreter).
	bss      []DataSym
	bssIndex map[string]int
	bssSize  int
}

// bssSymbol returns the symbol of a zero-initialized, word-aligned
// writable item of size bytes named name, reserving it on first use.
func (p *rodataPool) bssSymbol(name string, size int) string {
	if _, ok := p.bssIndex[name]; ok {
		return name
	}
	if p.bssIndex == nil {
		p.bssIndex = map[string]int{}
	}
	p.bssIndex[name] = len(p.bss)
	p.bss = append(p.bss, DataSym{Name: name, Offset: p.bssSize, Size: size})
	p.bssSize += (size + 7) &^ 7
	return name
}

// bssBase is the offset of the writable data from the start of the
// constants, where one address space holds both.
func (p *rodataPool) bssBase() int { return (len(p.bytes) + 7) &^ 7 }

// stringSymbol returns the symbol of a constant string with the layout of
// strings.go: an 8-byte aligned length word, then the bytes, a NUL, and
// zero padding to the next word. The symbol is the first byte, so its
// address is the string value.
func (p *rodataPool) stringSymbol(text string) string {
	digest := hash.Bytes([]byte(text))
	name := ".Lstr." + hex.EncodeToString(digest[:8])
	if _, ok := p.index[name]; ok {
		return name
	}
	if p.index == nil {
		p.index = map[string]int{}
	}
	for len(p.bytes)%8 != 0 {
		p.bytes = append(p.bytes, 0)
	}
	p.bytes = binary.LittleEndian.AppendUint64(p.bytes, uint64(len(text)))
	off := len(p.bytes)
	p.bytes = append(p.bytes, text...)
	p.bytes = append(p.bytes, 0)
	for len(p.bytes)%8 != 0 {
		p.bytes = append(p.bytes, 0)
	}
	p.index[name] = len(p.syms)
	p.syms = append(p.syms, DataSym{Name: name, Offset: off, Size: len(text) + 1})
	return name
}

// wordsSymbol returns the symbol of a constant table of 64-bit words,
// 8-byte aligned and little-endian like every target's memory; the
// symbol is the first word.
func (p *rodataPool) wordsSymbol(words []uint64) string {
	raw := make([]byte, 0, 8*len(words))
	for _, w := range words {
		raw = binary.LittleEndian.AppendUint64(raw, w)
	}
	digest := hash.Bytes(raw)
	name := ".Lwords." + hex.EncodeToString(digest[:8])
	if _, ok := p.index[name]; ok {
		return name
	}
	if p.index == nil {
		p.index = map[string]int{}
	}
	for len(p.bytes)%8 != 0 {
		p.bytes = append(p.bytes, 0)
	}
	off := len(p.bytes)
	p.bytes = append(p.bytes, raw...)
	p.index[name] = len(p.syms)
	p.syms = append(p.syms, DataSym{Name: name, Offset: off, Size: len(raw)})
	return name
}

// symbol returns the item named name: a constant, or a writable item at
// its offset from the start of the constants (bssBase).
func (p *rodataPool) symbol(name string) (DataSym, bool) {
	if p == nil {
		return DataSym{}, false
	}
	if i, ok := p.index[name]; ok {
		return p.syms[i], true
	}
	if i, ok := p.bssIndex[name]; ok {
		s := p.bss[i]
		s.Offset += p.bssBase()
		return s, true
	}
	return DataSym{}, false
}

func errUnknownConstant(fn, sym string) error {
	return fmt.Errorf("backend: %s: unknown constant %q", fn, sym)
}
