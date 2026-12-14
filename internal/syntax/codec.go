package syntax

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	jsonv2 "encoding/json/v2"
	"fmt"
	"strconv"
	"sync"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

const cstMagic = "HILCST1\n"

const maxCSTScratch = 1 << 20

var cstEncodingPool = sync.Pool{New: func() any { return new(bytes.Buffer) }}

// Encode returns the canonical, independently owned CST payload.
func Encode(f *File) ([]byte, error) {
	buf, err := encodeCST(f)
	if err != nil {
		return nil, err
	}
	if buf.Cap() > maxCSTScratch {
		return buf.Bytes(), nil
	}
	out := bytes.Clone(buf.Bytes())
	releaseCST(buf)
	return out, nil
}

// ContentHash hashes the canonical CST payload without retaining a copy.
func ContentHash(f *File) (hash.Hash, error) {
	buf, err := encodeCST(f)
	if err != nil {
		return hash.Hash{}, err
	}
	digest := hash.Bytes(buf.Bytes())
	releaseCST(buf)
	return digest, nil
}

func releaseCST(buf *bytes.Buffer) {
	if buf.Cap() <= maxCSTScratch {
		buf.Reset()
		cstEncodingPool.Put(buf)
	}
}

// These records contain the File fields before and after Spans, in wire
// order. Keep encoding/json in charge of escaping and the recursive CST.
type cstHeader struct {
	Module     string
	ModuleSpan ir.Span
	Decls      []Decl
}

type cstTrailer struct {
	FileHash   hash.Hash
	Directives []Directive
	Comments   []Comment
	ProofNotes []string
	Attributes []Attribute
	Source     []byte
}

func encodeCST(f *File) (*bytes.Buffer, error) {
	if f == nil {
		return nil, fmt.Errorf("syntax.Encode: nil file")
	}
	buf := cstEncodingPool.Get().(*bytes.Buffer)
	// Reserve for the token spans and source. This is only a sizing hint;
	// declarations can dominate the wire size and grow the same buffer.
	const spanSizeHint = 160
	hint := 256 + spanSizeHint*min(len(f.Spans), maxCSTScratch/spanSizeHint) +
		4*min(len(f.Source), maxCSTScratch/4)
	buf.Grow(min(hint, maxCSTScratch))
	buf.WriteString(cstMagic)
	if err := jsonv2.MarshalWrite(buf, &cstHeader{f.Module, f.ModuleSpan, f.Decls}, json.DefaultOptionsV1()); err != nil {
		releaseCST(buf)
		return nil, err
	}
	buf.Truncate(buf.Len() - 1) // replace the header's closing brace
	buf.WriteString(`,"Spans":`)
	buf.Write(appendFileSpans(buf.AvailableBuffer(), f))

	trailer := buf.Len()
	t := cstTrailer{f.FileHash, f.Directives, f.Comments, f.ProofNotes, f.Attributes, f.Source}
	if err := jsonv2.MarshalWrite(buf, &t, json.DefaultOptionsV1()); err != nil {
		releaseCST(buf)
		return nil, err
	}
	buf.Bytes()[trailer] = ',' // replace the trailer's opening brace
	return buf, nil
}

const (
	spanFileJSON = `{"File":"`
	spanLoJSON   = `","Lo":`
)

func appendFileSpans(dst []byte, f *File) []byte {
	if f.Spans == nil {
		return append(dst, "null"...)
	}
	dst = append(dst, '[')
	if len(f.Spans) != 0 {
		// Lexer spans share the source hash. Emit its text once, but
		// preserve other file hashes in synthetic or decoded CSTs.
		var common [len(spanFileJSON) + 2*len(hash.Hash{}) + len(spanLoJSON)]byte
		prefix := appendSpanPrefix(common[:0], &f.FileHash)
		for i := range f.Spans {
			if i != 0 {
				dst = append(dst, ',')
			}
			s := &f.Spans[i]
			if s.File == f.FileHash {
				dst = append(dst, prefix...)
			} else {
				dst = appendSpanPrefix(dst, &s.File)
			}
			dst = strconv.AppendUint(dst, uint64(s.Lo), 10)
			dst = append(dst, `,"Hi":`...)
			dst = strconv.AppendUint(dst, uint64(s.Hi), 10)
			dst = append(dst, '}')
		}
	}
	return append(dst, ']')
}

// appendSpanPrefix writes a span's file hash as hash.Hash.MarshalText
// spells it.
func appendSpanPrefix(dst []byte, file *hash.Hash) []byte {
	dst = append(dst, spanFileJSON...)
	dst = hex.AppendEncode(dst, file[:])
	return append(dst, spanLoJSON...)
}

// Decode reverses Encode. When file is non-zero it is installed on the decoded
// file and all spans whose file hash is the zero value.
func Decode(data []byte, file hash.Hash) (*File, error) {
	if len(data) < len(cstMagic) || string(data[:len(cstMagic)]) != cstMagic {
		return nil, fmt.Errorf("syntax.Decode: invalid CST encoding")
	}
	var f File
	if err := json.Unmarshal(data[len(cstMagic):], &f); err != nil {
		return nil, err
	}
	if file != (hash.Hash{}) {
		f.FileHash = file
		for i := range f.Spans {
			if f.Spans[i].File == (hash.Hash{}) {
				f.Spans[i].File = file
			}
		}
	}
	return &f, nil
}

// Bytes returns the canonical encoding of f, or nil when f cannot be encoded.
// It is a convenience wrapper for content-addressing a CST.
func Bytes(f *File) []byte {
	b, err := Encode(f)
	if err != nil {
		return nil
	}
	return b
}
