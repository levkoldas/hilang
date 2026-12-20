package backend

import (
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sync"

	"hilang/internal/hash"
)

// relConstResult: a function without parameters whose every return was
// replaced by the constant the frontend proved it returns
// (specializeConstantResult). The payload is the module's build inputs
// (its CORE module, which the kernel admitted and the build record binds),
// the function's text before the change and the constant
// (constResultPayload). Its checker re-derives the constant from the CORE
// alone: the reference lowering of the CORE module (reference.go, the
// specification every built function is proved equal to) runs the
// function to a normal return of the constant, with no system call —
// a parameterless function that performs no effect but allocation has
// that one run — and the after text is the before text with every
// return of the constant.
const relConstResult = "constant-result"

// constResultFuel bounds the reference run of a constant-result check.
const constResultFuel = 1 << 22

// constResultClaim returns the claim of specializing before (of m) to
// fn, when m keeps its build inputs.
func constResultClaim(m *Module, before *Function) (ruleClaim, bool) {
	if m == nil || m.build == nil || before.Facts.Constant == nil {
		return ruleClaim{}, false
	}
	return ruleClaim{relation: relConstResult, lhs: constResultPayload(*m.build, before, *before.Facts.Constant)}, true
}

func constResultPayload(in buildInputs, before *Function, c uint64) []byte {
	build := encodeBuildPayload(in, nil)
	out := binary.AppendUvarint(nil, uint64(len(build)))
	out = append(out, build...)
	text := before.appendText(nil)
	out = binary.AppendUvarint(out, uint64(len(text)))
	out = append(out, text...)
	return binary.AppendUvarint(out, c)
}

var errConstPayload = errors.New("backend: malformed constant-result payload")

// constResultRefs caches the reference modules of the constant-result
// payloads by the digest of their build inputs.
var constResultRefs struct {
	sync.Mutex
	m map[hash.Hash]*constResultRef
}

type constResultRef struct {
	once sync.Once
	m    *Module
	err  error
}

func referenceModuleOf(build []byte) (*Module, error) {
	key := hash.Bytes(build)
	constResultRefs.Lock()
	if constResultRefs.m == nil || len(constResultRefs.m) > 16 {
		constResultRefs.m = map[hash.Hash]*constResultRef{}
	}
	r := constResultRefs.m[key]
	if r == nil {
		r = &constResultRef{}
		constResultRefs.m[key] = r
	}
	constResultRefs.Unlock()
	r.once.Do(func() {
		in, texts, err := decodeBuildPayload(build)
		if err != nil {
			r.err = err
			return
		}
		if len(texts) != 0 {
			r.err = errConstPayload
			return
		}
		r.m, _, r.err = referenceModule(in)
	})
	return r.m, r.err
}

// checkConstResultPayload re-checks a relConstResult claim.
func checkConstResultPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	field := func() ([]byte, bool) {
		l, w := binary.Uvarint(payload)
		if w <= 0 || l > uint64(len(payload)-w) {
			return nil, false
		}
		f := payload[w : w+int(l)]
		payload = payload[w+int(l):]
		return f, true
	}
	build, ok1 := field()
	text, ok2 := field()
	c, w := binary.Uvarint(payload)
	if !ok1 || !ok2 || w <= 0 || w != len(payload) {
		return errConstPayload
	}
	before, err := ParseFunction(string(text))
	if err != nil {
		return err
	}
	if before.Hash() != beforeHash {
		return errors.New("backend: constant-result payload is not the claimed function")
	}
	after := cloneFunction(before)
	after.Facts.Constant = &c
	specializeConstantResult(after, &Report{})
	if after.Hash() != afterHash {
		return errors.New("backend: the claimed function is not the constant's specialization")
	}
	if len(before.Params) != 0 {
		return fmt.Errorf("backend: %s has parameters: its result is no constant", before.Name)
	}
	ref, err := referenceModuleOf(build)
	if err != nil {
		return err
	}
	i := slices.IndexFunc(ref.Functions, func(f Function) bool { return f.Name == before.Name })
	if i < 0 {
		return fmt.Errorf("backend: %s has no reference lowering", before.Name)
	}
	fn := &ref.Functions[i]
	if len(fn.Params) != 0 || fn.Facts.OpenRow || slices.ContainsFunc(fn.Facts.Effects, func(e string) bool { return canonicalEffectLabel(e) != "alloc" }) {
		return fmt.Errorf("backend: %s performs effects: one run does not decide its result", before.Name)
	}
	in := newInterpreter(ref, nil)
	in.indexFunctions()
	in.resetRun(constResultFuel)
	o, err := in.callOutcome(fn, nil)
	if err != nil {
		return err
	}
	if o.kind != outReturned || o.value != c || len(o.trace) != 0 {
		return fmt.Errorf("backend: the reference lowering of %s does not return %d", before.Name, c)
	}
	return nil
}
