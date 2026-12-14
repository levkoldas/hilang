package cbor

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// maxDepth bounds the nesting of decoded arrays and maps.
const maxDepth = 512

// Decode parses one canonically encoded CBOR item filling all of data.
// Unsigned integers decode to uint64, negative ones to int64, byte strings
// to []byte, text strings to string, arrays to []any, text-keyed maps to
// map[string]any, booleans to bool, null to nil and floats to float64.
// Anything outside that subset or not in deterministic form (RFC 8949
// §4.2.1: shortest heads, sorted unique keys, shortest exact floats,
// definite lengths) is an error, so re-encoding a decoded item with
// EncodeMaps reproduces data exactly.
func Decode(data []byte) (any, error) {
	d := decoder{data: data}
	v, err := d.item(0)
	if err != nil {
		return nil, err
	}
	if d.pos != len(data) {
		return nil, fmt.Errorf("cbor: %d trailing bytes", len(data)-d.pos)
	}
	return v, nil
}

type decoder struct {
	data []byte
	pos  int
}

func (d *decoder) fail(format string, args ...any) error {
	return fmt.Errorf("cbor: offset %d: "+format, append([]any{d.pos}, args...)...)
}

func (d *decoder) take(n uint64) ([]byte, error) {
	if n > uint64(len(d.data)-d.pos) {
		return nil, d.fail("item of %d bytes overruns the input", n)
	}
	b := d.data[d.pos : d.pos+int(n)]
	d.pos += int(n)
	return b, nil
}

// head reads an item header, requiring the shortest argument encoding.
func (d *decoder) head() (major byte, arg uint64, info byte, err error) {
	b, err := d.take(1)
	if err != nil {
		return 0, 0, 0, err
	}
	major, info = b[0]>>5, b[0]&0x1f
	if major == 7 {
		return major, 0, info, nil
	}
	switch {
	case info < 24:
		return major, uint64(info), info, nil
	case info <= 27:
		ext, err := d.take(1 << (info - 24))
		if err != nil {
			return 0, 0, 0, err
		}
		var min uint64
		switch info {
		case 24:
			arg, min = uint64(ext[0]), 24
		case 25:
			arg, min = uint64(binary.BigEndian.Uint16(ext)), 1<<8
		case 26:
			arg, min = uint64(binary.BigEndian.Uint32(ext)), 1<<16
		default:
			arg, min = binary.BigEndian.Uint64(ext), 1<<32
		}
		if arg < min {
			return 0, 0, 0, d.fail("non-shortest argument encoding")
		}
		return major, arg, info, nil
	}
	return 0, 0, 0, d.fail("indefinite length or reserved header 0x%02x", b[0])
}

func (d *decoder) item(depth int) (any, error) {
	if depth > maxDepth {
		return nil, d.fail("nesting deeper than %d", maxDepth)
	}
	major, arg, info, err := d.head()
	if err != nil {
		return nil, err
	}
	switch major {
	case 0:
		return arg, nil
	case 1:
		if arg > math.MaxInt64 {
			return nil, d.fail("negative integer below int64")
		}
		return -1 - int64(arg), nil
	case 2:
		b, err := d.take(arg)
		if err != nil {
			return nil, err
		}
		return bytes.Clone(b), nil
	case 3:
		b, err := d.take(arg)
		if err != nil {
			return nil, err
		}
		return string(b), nil
	case 4:
		if arg > uint64(len(d.data)-d.pos) {
			return nil, d.fail("array of %d items overruns the input", arg)
		}
		out := make([]any, 0, arg)
		for range arg {
			v, err := d.item(depth + 1)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	case 5:
		if arg > uint64(len(d.data)-d.pos)/2 {
			return nil, d.fail("map of %d entries overruns the input", arg)
		}
		out := make(map[string]any, arg)
		prev := ""
		for i := range arg {
			k, err := d.item(depth + 1)
			if err != nil {
				return nil, err
			}
			key, ok := k.(string)
			if !ok {
				return nil, d.fail("map key is not a text string")
			}
			if i > 0 && CompareTextKeys(prev, key) >= 0 {
				return nil, d.fail("map key %q is out of canonical order or repeated", key)
			}
			prev = key
			v, err := d.item(depth + 1)
			if err != nil {
				return nil, err
			}
			out[key] = v
		}
		return out, nil
	case 6:
		return nil, d.fail("tags are not supported")
	}
	return d.simple(info)
}

func (d *decoder) simple(info byte) (any, error) {
	start := d.pos - 1
	var f float64
	switch info {
	case 20:
		return false, nil
	case 21:
		return true, nil
	case 22:
		return nil, nil
	case 25:
		b, err := d.take(2)
		if err != nil {
			return nil, err
		}
		f = halfToFloat(binary.BigEndian.Uint16(b))
	case 26:
		b, err := d.take(4)
		if err != nil {
			return nil, err
		}
		f = float64(math.Float32frombits(binary.BigEndian.Uint32(b)))
	case 27:
		b, err := d.take(8)
		if err != nil {
			return nil, err
		}
		f = math.Float64frombits(binary.BigEndian.Uint64(b))
	default:
		return nil, d.fail("unsupported simple value %d", info)
	}
	if !bytes.Equal(appendFloat(nil, f), d.data[start:d.pos]) {
		return nil, errors.New("cbor: float is not in its shortest exact form")
	}
	return f, nil
}

func halfToFloat(h uint16) float64 {
	sign := 1.0
	if h&0x8000 != 0 {
		sign = -1
	}
	exp, mant := int(h>>10)&0x1f, float64(h&0x3ff)
	switch exp {
	case 0:
		return sign * math.Ldexp(mant, -24)
	case 0x1f:
		if mant != 0 {
			return math.NaN()
		}
		return math.Inf(int(sign))
	}
	return sign * math.Ldexp(1024+mant, exp-25)
}
