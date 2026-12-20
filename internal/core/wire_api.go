package core

import (
	"bytes"
	"fmt"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// The entry points of the wire format that admission does not use:
// encoding whole modules (the elaborator and the passes write CORE
// payloads) and decoding them for the passes and tools. Check decodes
// with decodeAddressed and DecodeData (wire.go) and never encodes a
// module; its admission memo fingerprints declarations and table
// entries with the declaration and term encoders (wire_encode.go).

// Decode reuses the last program if data is the payload it last saw or
// its fields are byte-identical to it, and otherwise each of its
// declarations whose encoding is unchanged. A payload passed to Decode
// must not change afterwards: the decoder recognises the payload it saw
// last by its memory.
func (d *Decoder) Decode(data []byte) (*ModuleData, error) {
	if d.module != nil && len(data) != 0 && len(data) == len(d.last) && &data[0] == &d.last[0] {
		return d.module, nil
	}
	return d.decode(data, hash.Hash{})
}

// Decode decodes an ir.Module payload, verifying its IR layer.
func Decode(m ir.Module) (ModuleData, error) {
	if m.IR != ir.CORE && m.IR != ir.ELAB {
		return ModuleData{}, fmt.Errorf("core: module IR %s is not CORE/ELAB", m.IR)
	}
	return DecodeData(m.Data)
}

// Encode returns the canonical CBOR payload used as ir.Module.Data.
func Encode(md ModuleData) []byte {
	return encodeScratch(&md).ownedBytes()
}

func encodeScratch(md *ModuleData) *wireEncoder {
	e := wireScratch.Get().(*wireEncoder)
	e.module(md)
	return e
}

func (e *wireEncoder) ownedBytes() []byte {
	if cap(e.Encoder) > maxWireScratch {
		return e.Encoder // too large to put back in the pool; transfer ownership
	}
	out := bytes.Clone(e.Encoder)
	e.release()
	return out
}

// EncodeChanged returns data unchanged if it is already the canonical
// encoding of md. Otherwise it returns a newly owned canonical payload.
func EncodeChanged(md ModuleData, data []byte) ([]byte, bool) {
	e := encodeScratch(&md)
	if !bytes.Equal(e.Encoder, data) {
		return e.ownedBytes(), true
	}
	e.release()
	return data, false
}

// MatchesEncoding reports whether data is exactly the canonical encoding of md.
func MatchesEncoding(md ModuleData, data []byte) bool {
	e := encodeScratch(&md)
	match := bytes.Equal(e.Encoder, data)
	e.release()
	return match
}

// normalizeModule applies the wire decoder's defaults and conversions for
// synthetic CORE checks. The decoded tree owns its strings and byte strings.
func normalizeModule(md *ModuleData) (ModuleData, error) {
	e := encodeScratch(md)
	out, err := DecodeData(e.Encoder)
	e.release()
	return out, err
}

func (e *wireEncoder) module(md *ModuleData) {
	e.Map(9)
	e.Text("decls")
	e.Array(len(md.Decls))
	for i := range md.Decls {
		e.decl(&md.Decls[i])
	}
	e.Text("spans")
	e.Array(len(md.Spans))
	for i := range md.Spans {
		e.span(&md.Spans[i])
	}
	e.Text("erased")
	e.Uint(md.ProofsErased)
	e.Text("module")
	e.Text(md.Module)
	e.Text("source")
	e.ByteString(md.Source[:])
	e.Text("version")
	e.Uint(md.Version)
	e.Text("diagnostics")
	e.Array(len(md.Diagnostics))
	for i := range md.Diagnostics {
		d := &md.Diagnostics[i]
		e.Map(3)
		e.Text("code")
		e.Text(d.Code)
		e.Text("span")
		e.span(&d.Span)
		e.Text("message")
		e.Text(d.Message)
	}
	e.Text("obligations")
	e.Array(len(md.Obligations))
	for i := range md.Obligations {
		e.obligation(&md.Obligations[i])
	}
	e.Text("certificates")
	e.Array(len(md.Certificates))
	for i := range md.Certificates {
		e.certificate(&md.Certificates[i])
	}
}
