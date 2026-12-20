package core

import (
	"bytes"
	"fmt"
	"hash/maphash"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Decoder keeps the last decoded CORE program for one pass pipeline. The
// returned ModuleData is shared with later decodes and must be treated as
// immutable. Use DecodeData when an independently owned tree is needed.
//
// Decoding is incremental by content: a declaration whose encoding is
// byte-identical to one of the last program's is neither validated nor
// decoded again, and the new program shares its decoded tree. Decoding a
// declaration is a function of its bytes alone (a CBOR item is
// self-delimiting and declFromMap reads nothing outside it), so the shared
// tree is exactly what decoding it again would produce.
type Decoder struct {
	last   []byte    // the payload last decoded or matched (Decode's identity check)
	addr   hash.Hash // its verified content address, or zero (decodeAddressed)
	fields [][]byte  // the raw key/value pairs of the last program
	module *ModuleData
	decls  []decodedDecl // the last program's declarations, in order
	// byRaw indexes decls by a hash of their encoding, built on the first
	// declaration a decode does not find at its position.
	byRaw map[uint64]int
}

// decodedDecl is one declaration of the last program: its encoding (a
// slice of the decoder's copy of that program's payload) and its tree.
type decodedDecl struct {
	raw    []byte
	decl   Decl
	digest hash.Hash // hash.Bytes(raw), once declDigests computed it
}

var declSeed = maphash.MakeSeed()

// decodeAddressed is Decode for a payload whose content address h was
// just verified against its bytes. It recognises the last program by its
// address, never by memory, and compares declarations with its own copy
// of the last payload, so changes to any payload's bytes after the call
// cannot make it reuse a tree those bytes no longer encode.
func (d *Decoder) decodeAddressed(data []byte, h hash.Hash) (*ModuleData, error) {
	if d.module != nil && d.addr == h && h != (hash.Hash{}) {
		return d.module, nil
	}
	return d.decode(data, h)
}

func (d *Decoder) decode(data []byte, h hash.Hash) (*ModuleData, error) {
	if d.module == nil || !d.matchesFields(data) {
		md, err := decodeData(bytes.Clone(data), d)
		if err != nil {
			return nil, err
		}
		d.module = &md
	}
	d.last, d.addr = data, h
	return d.module, nil
}

// matchesFields reports whether data is a map of exactly the remembered
// key/value pairs, in order.
func (d *Decoder) matchesFields(data []byte) bool {
	r := cborReader{data: data}
	major, info, err := r.head()
	if err != nil || major != 5 {
		return false
	}
	n, err := r.count(info)
	if err != nil || n != uint64(len(d.fields)) {
		return false
	}
	for _, f := range d.fields {
		if !bytes.HasPrefix(data[r.off:], f) {
			return false
		}
		r.off += len(f)
	}
	return r.off == len(data)
}

// knownDecl is the index of the last program's declaration whose encoding
// begins data at position i of the declarations or at the position after
// the last one reused (cursor), or -1. A CBOR item is self-delimiting, so
// an encoding that prefixes data is the item there.
func (d *Decoder) knownDecl(data []byte, i, cursor int) int {
	for _, k := range [2]int{i, cursor} {
		if k < len(d.decls) && bytes.HasPrefix(data, d.decls[k].raw) {
			return k
		}
	}
	return -1
}

// declWithRaw is the index of the last program's declaration encoded as
// raw, or -1.
func (d *Decoder) declWithRaw(raw []byte) int {
	if d.byRaw == nil {
		d.byRaw = make(map[uint64]int, len(d.decls))
		for k := range d.decls {
			d.byRaw[maphash.Bytes(declSeed, d.decls[k].raw)] = k
		}
	}
	if k, ok := d.byRaw[maphash.Bytes(declSeed, raw)]; ok && bytes.Equal(d.decls[k].raw, raw) {
		return k
	}
	return -1
}

// remember records the decoded program's fields and declarations from
// the validated tape, without walking the nested payload twice.
func (d *Decoder) remember(root wireValue, md *ModuleData) {
	clear(d.fields)
	d.fields = d.fields[:0]
	r := root.reader
	for k, end := root.first(), root.next().index; k.index < end; {
		next := k.next().next()
		start, stop := r.items[k.index].offset, r.items[next.index].offset
		d.fields = append(d.fields, r.data[start:stop])
		k = next
	}
	decls := make([]decodedDecl, 0, len(md.Decls))
	if v := (wireMap{root}).lookup("decls"); len(md.Decls) > 0 {
		i := 0
		for item := range v.values {
			start, stop := r.items[item.index].offset, r.items[item.next().index].offset
			dd := decodedDecl{raw: r.data[start:stop], decl: md.Decls[i]}
			if k, ok := r.reused[item.index]; ok {
				dd.digest = d.decls[k].digest
			}
			decls = append(decls, dd)
			i++
		}
	}
	d.decls, d.byRaw = decls, nil
}

// declDigests are the content digests of the last program's
// declarations, in order: equal digests are equal encodings, hence equal
// decoded trees. A declaration shared with an earlier program keeps the
// digest computed then.
func (d *Decoder) declDigests() []hash.Hash {
	out := make([]hash.Hash, len(d.decls))
	for i := range d.decls {
		dd := &d.decls[i]
		if dd.digest == (hash.Hash{}) {
			dd.digest = hash.Bytes(dd.raw)
		}
		out[i] = dd.digest
	}
	return out
}

// DecodeData decodes a CORE/ELAB module payload.
func DecodeData(data []byte) (ModuleData, error) {
	return decodeData(data, nil)
}

func decodeData(data []byte, cache *Decoder) (ModuleData, error) {
	r := borrowCBOR(data)
	defer r.release()
	var v wireValue
	var err error
	if cache == nil {
		v, err = r.document()
	} else {
		v, err = r.moduleDocument(cache)
	}
	if err != nil {
		return ModuleData{}, err
	}
	md, err := moduleFromMap(v)
	if err == nil && cache != nil {
		cache.remember(v, &md)
	}
	return md, err
}

func moduleFromMap(v wireValue) (ModuleData, error) {
	var md ModuleData
	m, err := asMap(v, "module")
	if err != nil {
		return md, err
	}
	if md.Version, err = fieldUint(m, "version"); err != nil {
		return md, err
	}
	if md.Module, err = fieldString(m, "module"); err != nil {
		return md, err
	}
	if err = fieldHash(m, "source", &md.Source); err != nil {
		return md, err
	}
	if md.Spans, err = wireSlice(m.lookup("spans"), "spans", spanFromMap); err != nil {
		return md, err
	}
	if md.Decls, err = wireSlice(m.lookup("decls"), "decls", moduleDecl); err != nil {
		return md, err
	}
	if md.Obligations, err = wireSlice(m.lookup("obligations"), "obligations", obligationFromMap); err != nil {
		return md, err
	}
	if err = eachField(m, "certificates", func(v wireValue) error {
		c, err := certificateFromMap(v)
		if err == nil {
			md.Certificates = append(md.Certificates, *c)
		}
		return err
	}); err != nil {
		return md, err
	}
	if md.ProofsErased, err = fieldUint(m, "erased"); err != nil {
		return md, err
	}
	if md.Diagnostics, err = wireSlice(m.lookup("diagnostics"), "diagnostics", diagnosticFromMap); err != nil {
		return md, err
	}
	return md, nil
}

func spanFromMap(v wireValue) (ir.Span, error) {
	var s ir.Span
	m, err := asMap(v, "span")
	if err != nil {
		return s, err
	}
	// The encoder writes hi, lo, file. A span in that form has exactly six
	// scalar tape entries; wider or unusual records use the schema reader.
	r, i := v.reader, v.index
	items, data := r.items, r.data
	if items[i].next == i+7 &&
		string(data[items[i+1].offset:items[i+2].offset]) == "\x62hi" &&
		string(data[items[i+3].offset:items[i+4].offset]) == "\x62lo" &&
		string(data[items[i+5].offset:items[i+6].offset]) == "\x64file" {
		hi, lo, file := items[i+2].offset, items[i+4].offset, items[i+6].offset
		end := items[i+7].offset
		if data[hi] < 27 && data[lo] < 27 &&
			end-file == 2+len(s.File) && data[file] == 0x58 && data[file+1] == byte(len(s.File)) {
			s.Hi = readSpanOffset(data[hi:])
			s.Lo = readSpanOffset(data[lo:])
			copy(s.File[:], data[file+2:end])
			return s, nil
		}
	}
	var file, low, high wireValue
	for key, value := range m.entries {
		switch string(key) {
		case "file":
			file = value
		case "lo":
			low = value
		case "hi":
			high = value
		}
	}
	if err = wireHash(file, "file", &s.File); err != nil {
		return s, err
	}
	lo, err := optionalUint(low, "lo")
	if err != nil {
		return s, err
	}
	hi, err := optionalUint(high, "hi")
	if err != nil {
		return s, err
	}
	s.Lo, s.Hi = uint32(lo), uint32(hi)
	return s, nil
}

func readSpanOffset(data []byte) uint32 {
	if data[0] < 24 {
		return uint32(data[0])
	}
	return uint32(longCount(data[0], data[1:]))
}

func termFromMap(v wireValue) (*Term, error) {
	if isNull(v) {
		return nil, nil
	}
	m, err := asMap(v, "term")
	if err != nil {
		return nil, err
	}
	// Keep just the tape indices in each recursive frame. Resolve them in
	// schema order after collecting the last occurrence of each field.
	var f struct {
		id, kind, name, text, value, mult, universe int
		args, binds, typ, effect, grade, formula    int
		cases, pattern, proof, span                 int
	}
	r := v.reader
	for key, end := m.index+1, r.items[m.index].next; key < end; key = r.items[key+1].next {
		value := key + 1 // each validated text key occupies one tape entry
		switch string((wireValue{r, key}).payload()) {
		case "id":
			f.id = value
		case "kind":
			f.kind = value
		case "name":
			f.name = value
		case "text":
			f.text = value
		case "value":
			f.value = value
		case "mult":
			f.mult = value
		case "universe":
			f.universe = value
		case "args":
			f.args = value
		case "binds":
			f.binds = value
		case "type":
			f.typ = value
		case "effect":
			f.effect = value
		case "grade":
			f.grade = value
		case "formula":
			f.formula = value
		case "cases":
			f.cases = value
		case "pattern":
			f.pattern = value
		case "proof":
			f.proof = value
		case "span":
			f.span = value
		}
	}
	t := r.allocTerm()
	id, err := optionalUint(r.valueAt(f.id), "id")
	if err != nil {
		return nil, err
	}
	t.ID = ir.NodeID(id)
	k, err := optionalUint(r.valueAt(f.kind), "kind")
	if err != nil {
		return nil, err
	}
	t.Kind = TermKind(k)
	if t.Name, err = optionalString(r.valueAt(f.name), "name"); err != nil {
		return nil, err
	}
	if t.Text, err = optionalString(r.valueAt(f.text), "text"); err != nil {
		return nil, err
	}
	if t.Value, err = optionalUint(r.valueAt(f.value), "value"); err != nil {
		return nil, err
	}
	mu, err := optionalUint(r.valueAt(f.mult), "mult")
	if err != nil {
		return nil, err
	}
	t.Mult = ir.Mult(mu)
	if u, err := optionalUint(r.valueAt(f.universe), "universe"); err != nil {
		return nil, err
	} else {
		t.Universe = uint32(u)
	}
	if t.Args, err = wireSlice(r.valueAt(f.args), "args", termFromMap); err != nil {
		return nil, err
	}
	if t.Binds, err = wireSlice(r.valueAt(f.binds), "binds", bindingFromMap); err != nil {
		return nil, err
	}
	if t.Type, err = termFromMap(r.valueAt(f.typ)); err != nil {
		return nil, err
	}
	if effect := r.valueAt(f.effect); !isNull(effect) {
		rm, err := asMap(effect, "term.effect")
		if err != nil {
			return nil, err
		}
		if err = eachField(rm, "labels", func(v wireValue) error {
			s, err := asString(v, "row label")
			if err == nil {
				t.Effect.Labels = append(t.Effect.Labels, s)
			}
			return err
		}); err != nil {
			return nil, err
		}
		if t.Effect.Tail, err = fieldString(rm, "tail"); err != nil {
			return nil, err
		}
		if t.Effect.Closed, err = fieldBool(rm, "closed"); err != nil {
			return nil, err
		}
	}
	if g := r.valueAt(f.grade); !isNull(g) {
		gm, err := asMap(g, "term.grade")
		if err != nil {
			return nil, err
		}
		if t.Grade, err = readGrade(gm); err != nil {
			return nil, err
		}
	}
	if formula := r.valueAt(f.formula); !isNull(formula) {
		if t.Formula, err = formulaFromMap(formula); err != nil {
			return nil, err
		}
	}
	if t.Cases, err = wireSlice(r.valueAt(f.cases), "cases", caseFromMap); err != nil {
		return nil, err
	}
	if p := r.valueAt(f.pattern); !isNull(p) {
		if t.Pattern, err = patternFromMap(p); err != nil {
			return nil, err
		}
	}
	if p := r.valueAt(f.proof); !isNull(p) {
		if t.Proof, err = proofFromMap(p); err != nil {
			return nil, err
		}
	}
	if s := r.valueAt(f.span); !isNull(s) {
		if t.Span, err = spanFromMap(s); err != nil {
			return nil, err
		}
	}
	return t, nil
}

func bindingFromMap(v wireValue) (*Binding, error) {
	if isNull(v) {
		return nil, nil
	}
	m, err := asMap(v, "binding")
	if err != nil {
		return nil, err
	}
	var b Binding
	if b.Name, err = fieldString(m, "name"); err != nil {
		return nil, err
	}
	mu, err := fieldUint(m, "mult")
	if err != nil {
		return nil, err
	}
	b.Mult = ir.Mult(mu)
	if b.Type, err = termFromMap(m.lookup("type")); err != nil {
		return nil, err
	}
	if b.Implicit, err = fieldBool(m, "implicit"); err != nil {
		return nil, err
	}
	if b.Instance, err = fieldBool(m, "instance"); err != nil {
		return nil, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if b.Span, err = spanFromMap(s); err != nil {
			return nil, err
		}
	}
	return &b, nil
}

func patternFromMap(v wireValue) (*Pattern, error) {
	if isNull(v) {
		return nil, nil
	}
	m, err := asMap(v, "pattern")
	if err != nil {
		return nil, err
	}
	var p Pattern
	k, err := fieldUint(m, "kind")
	if err != nil {
		return nil, err
	}
	p.Kind = PatternKind(k)
	if p.Name, err = fieldString(m, "name"); err != nil {
		return nil, err
	}
	if p.Lit, err = fieldString(m, "lit"); err != nil {
		return nil, err
	}
	implicit, err := fieldUint(m, "implicit")
	if err != nil {
		return nil, err
	}
	p.Implicit = int(implicit)
	if err = eachField(m, "args", func(v wireValue) error {
		a, err := patternFromMap(v)
		if err == nil {
			p.Args = append(p.Args, a)
		}
		return err
	}); err != nil {
		return nil, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if p.Span, err = spanFromMap(s); err != nil {
			return nil, err
		}
	}
	return &p, nil
}

func caseFromMap(v wireValue) (*Case, error) {
	m, err := asMap(v, "case")
	if err != nil {
		return nil, err
	}
	var c Case
	if c.Pattern, err = patternFromMap(m.lookup("pattern")); err != nil {
		return nil, err
	}
	if c.Body, err = termFromMap(m.lookup("body")); err != nil {
		return nil, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if c.Span, err = spanFromMap(s); err != nil {
			return nil, err
		}
	}
	return &c, nil
}

func gradeFromMap(v wireValue, where string) (*Grade, error) {
	m, err := asMap(v, where)
	if err != nil {
		return nil, err
	}
	g, err := readGrade(m)
	if err != nil {
		return nil, err
	}
	return &g, nil
}

func readGrade(m wireMap) (Grade, error) {
	var op, value, name, text, args wireValue
	for key, v := range m.entries {
		switch string(key) {
		case "op":
			op = v
		case "value":
			value = v
		case "name":
			name = v
		case "text":
			text = v
		case "args":
			args = v
		}
	}
	var g Grade
	u, err := optionalUint(op, "op")
	if err != nil {
		return g, err
	}
	g.Op = ir.GradeOp(u)
	if g.Value, err = optionalUint(value, "value"); err != nil {
		return g, err
	}
	if g.Name, err = optionalString(name, "name"); err != nil {
		return g, err
	}
	if g.Text, err = optionalString(text, "text"); err != nil {
		return g, err
	}
	if err = eachWireArray(args, "args", func(v wireValue) error {
		a, err := gradeFromMap(v, "grade")
		if err == nil {
			g.Args = append(g.Args, a)
		}
		return err
	}); err != nil {
		return g, err
	}
	return g, nil
}

func linExprFromMap(v wireValue) (*LinExpr, error) {
	if isNull(v) {
		return nil, nil
	}
	m, err := asMap(v, "linExpr")
	if err != nil {
		return nil, err
	}
	var l LinExpr
	if l.Const, err = fieldInt(m, "const"); err != nil {
		return nil, err
	}
	if c := m.lookup("coeff"); !isNull(c) {
		cm, err := asMap(c, "linExpr.coeff")
		if err != nil {
			return nil, err
		}
		l.Coeff = make(map[string]int64, int(cm.number()))
		// A duplicate key replaces even an ill-typed earlier value.
		var invalid map[string]error
		for key, v := range cm.entries {
			k := string(key)
			n, err := asInt(v, "coefficient")
			if err != nil {
				if invalid == nil {
					invalid = make(map[string]error)
				}
				invalid[k] = err
				continue
			}
			delete(invalid, k)
			l.Coeff[k] = n
		}
		for _, err := range invalid {
			return nil, err
		}
	}
	if err = eachField(m, "terms", func(v wireValue) error {
		t, err := termFromMap(v)
		if err == nil {
			l.Terms = append(l.Terms, t)
		}
		return err
	}); err != nil {
		return nil, err
	}
	return &l, nil
}

func formulaFromMap(v wireValue) (*Formula, error) {
	if isNull(v) {
		return nil, nil
	}
	m, err := asMap(v, "formula")
	if err != nil {
		return nil, err
	}
	var f Formula
	k, err := fieldUint(m, "kind")
	if err != nil {
		return nil, err
	}
	f.Kind = LogicOp(k)
	comp, err := fieldUint(m, "comp")
	if err != nil {
		return nil, err
	}
	f.Comp = CompOp(comp)
	if f.Left, err = linExprFromMap(m.lookup("left")); err != nil {
		return nil, err
	}
	if f.Right, err = linExprFromMap(m.lookup("right")); err != nil {
		return nil, err
	}
	if err = eachField(m, "args", func(v wireValue) error {
		a, err := formulaFromMap(v)
		if err == nil {
			f.Args = append(f.Args, a)
		}
		return err
	}); err != nil {
		return nil, err
	}
	if f.Text, err = fieldString(m, "text"); err != nil {
		return nil, err
	}
	if f.Var, err = fieldString(m, "var"); err != nil {
		return nil, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if f.Span, err = spanFromMap(s); err != nil {
			return nil, err
		}
	}
	return &f, nil
}

func proofFromMap(v wireValue) (*Proof, error) {
	if isNull(v) {
		return nil, nil
	}
	m, err := asMap(v, "proof")
	if err != nil {
		return nil, err
	}
	var p Proof
	k, err := fieldUint(m, "kind")
	if err != nil {
		return nil, err
	}
	p.Kind = ProofKind(k)
	if p.Goal, err = fieldString(m, "goal"); err != nil {
		return nil, err
	}
	if p.Formula, err = fieldString(m, "formula"); err != nil {
		return nil, err
	}
	if p.Tactic, err = fieldString(m, "tactic"); err != nil {
		return nil, err
	}
	if err = eachField(m, "args", func(v wireValue) error {
		a, err := proofFromMap(v)
		if err == nil {
			p.Args = append(p.Args, a)
		}
		return err
	}); err != nil {
		return nil, err
	}
	if c := m.lookup("cert"); !isNull(c) {
		if p.Cert, err = certificateFromMap(c); err != nil {
			return nil, err
		}
	}
	if s := m.lookup("span"); !isNull(s) {
		if p.Span, err = spanFromMap(s); err != nil {
			return nil, err
		}
	}
	return &p, nil
}

func certificateFromMap(v wireValue) (*Certificate, error) {
	if isNull(v) {
		return nil, nil
	}
	m, err := asMap(v, "certificate")
	if err != nil {
		return nil, err
	}
	var c Certificate
	if c.Version, err = fieldUint(m, "version"); err != nil {
		return nil, err
	}
	if err = fieldHash(m, "source", &c.Source); err != nil {
		return nil, err
	}
	if err = fieldHash(m, "goal", &c.Goal); err != nil {
		return nil, err
	}
	if c.Solver, err = fieldString(m, "solver"); err != nil {
		return nil, err
	}
	if c.Proof, err = fieldBytes(m, "proof"); err != nil {
		return nil, err
	}
	if c.Checker, err = fieldString(m, "checker"); err != nil {
		return nil, err
	}
	if err = fieldHash(m, "env", &c.EnvDigest); err != nil {
		return nil, err
	}
	return &c, nil
}

func obligationFromMap(v wireValue) (Obligation, error) {
	var o Obligation
	m, err := asMap(v, "obligation")
	if err != nil {
		return o, err
	}
	if o.ID, err = fieldUint(m, "id"); err != nil {
		return o, err
	}
	if o.Kind, err = fieldString(m, "kind"); err != nil {
		return o, err
	}
	if o.Goal, err = fieldString(m, "goal"); err != nil {
		return o, err
	}
	if f := m.lookup("formula"); !isNull(f) {
		if o.Formula, err = formulaFromMap(f); err != nil {
			return o, err
		}
	}
	if err = eachField(m, "assumptions", func(v wireValue) error {
		if v.head()>>5 != 3 {
			return fmt.Errorf("wire: obligation assumption is not a string")
		}
		o.Assumptions = append(o.Assumptions, string(v.payload()))
		return nil
	}); err != nil {
		return o, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if o.Span, err = spanFromMap(s); err != nil {
			return o, err
		}
	}
	if err = fieldHash(m, "cert", &o.CertHash); err != nil {
		return o, err
	}
	if o.Discharged, err = fieldBool(m, "discharged"); err != nil {
		return o, err
	}
	if o.Solver, err = fieldString(m, "solver"); err != nil {
		return o, err
	}
	return o, nil
}

func diagnosticFromMap(v wireValue) (Diagnostic, error) {
	var d Diagnostic
	m, err := asMap(v, "diagnostic")
	if err != nil {
		return d, err
	}
	if d.Code, err = fieldString(m, "code"); err != nil {
		return d, err
	}
	if d.Message, err = fieldString(m, "message"); err != nil {
		return d, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if d.Span, err = spanFromMap(s); err != nil {
			return d, err
		}
	}
	return d, nil
}

// moduleDecl decodes one of the module's declarations, or shares the
// last program's tree of one whose encoding the tape skipped as unchanged.
func moduleDecl(v wireValue) (Decl, error) {
	if k, ok := v.reader.reused[v.index]; ok {
		return v.reader.known.decls[k].decl, nil
	}
	return declFromMap(v)
}

func declFromMap(v wireValue) (Decl, error) {
	var d Decl
	m, err := asMap(v, "decl")
	if err != nil {
		return d, err
	}
	if d.Kind, err = fieldString(m, "kind"); err != nil {
		return d, err
	}
	if d.Name, err = fieldString(m, "name"); err != nil {
		return d, err
	}
	if err = eachField(m, "modifiers", func(v wireValue) error {
		s, err := asString(v, "modifier")
		if err == nil {
			d.Modifiers = append(d.Modifiers, s)
		}
		return err
	}); err != nil {
		return d, err
	}
	if err = eachField(m, "params", func(v wireValue) error {
		b, err := bindingFromMap(v)
		if err == nil {
			d.Params = append(d.Params, b)
		}
		return err
	}); err != nil {
		return d, err
	}
	if d.Result, err = termFromMap(m.lookup("result")); err != nil {
		return d, err
	}
	if r := m.lookup("effect"); !isNull(r) {
		rm, err := asMap(r, "decl.effect")
		if err != nil {
			return d, err
		}
		if err = eachField(rm, "labels", func(v wireValue) error {
			s, err := asString(v, "row label")
			if err == nil {
				d.Effect.Labels = append(d.Effect.Labels, s)
			}
			return err
		}); err != nil {
			return d, err
		}
		if d.Effect.Tail, err = fieldString(rm, "tail"); err != nil {
			return d, err
		}
		if d.Effect.Closed, err = fieldBool(rm, "closed"); err != nil {
			return d, err
		}
	}
	if g := m.lookup("grade"); !isNull(g) {
		gm, err := asMap(g, "decl.grade")
		if err != nil {
			return d, err
		}
		grade, err := readGrade(gm)
		if err != nil {
			return d, err
		}
		d.Grade = grade
	}
	if d.Body, err = termFromMap(m.lookup("body")); err != nil {
		return d, err
	}
	if p := m.lookup("proof"); !isNull(p) {
		if d.Proof, err = proofFromMap(p); err != nil {
			return d, err
		}
	}
	if err = eachField(m, "contracts", func(v wireValue) error {
		c, err := contractFromMap(v)
		if err == nil {
			d.Contracts = append(d.Contracts, c)
		}
		return err
	}); err != nil {
		return d, err
	}
	if err = eachField(m, "ops", func(v wireValue) error {
		om, err := asMap(v, "op")
		if err != nil {
			return err
		}
		var o Op
		if o.Name, err = fieldString(om, "name"); err != nil {
			return err
		}
		if o.Type, err = termFromMap(om.lookup("type")); err != nil {
			return err
		}
		if s := om.lookup("span"); !isNull(s) {
			if o.Span, err = spanFromMap(s); err != nil {
				return err
			}
		}
		d.Ops = append(d.Ops, &o)
		return nil
	}); err != nil {
		return d, err
	}
	if err = eachField(m, "ctors", func(v wireValue) error {
		cm, err := asMap(v, "ctor")
		if err != nil {
			return err
		}
		var c Ctor
		if c.Name, err = fieldString(cm, "name"); err != nil {
			return err
		}
		if c.Type, err = termFromMap(cm.lookup("type")); err != nil {
			return err
		}
		if s := cm.lookup("span"); !isNull(s) {
			if c.Span, err = spanFromMap(s); err != nil {
				return err
			}
		}
		d.Ctors = append(d.Ctors, &c)
		return nil
	}); err != nil {
		return d, err
	}
	if err = eachField(m, "clauses", func(v wireValue) error {
		cm, err := asMap(v, "clause")
		if err != nil {
			return err
		}
		var c Clause
		if c.Name, err = fieldString(cm, "name"); err != nil {
			return err
		}
		if err = eachField(cm, "patterns", func(v wireValue) error {
			p, err := patternFromMap(v)
			if err == nil {
				c.Patterns = append(c.Patterns, p)
			}
			return err
		}); err != nil {
			return err
		}
		if c.Body, err = termFromMap(cm.lookup("body")); err != nil {
			return err
		}
		if s := cm.lookup("span"); !isNull(s) {
			if c.Span, err = spanFromMap(s); err != nil {
				return err
			}
		}
		d.Clauses = append(d.Clauses, &c)
		return nil
	}); err != nil {
		return d, err
	}
	if err = eachField(m, "fields", func(v wireValue) error {
		fm, err := asMap(v, "field")
		if err != nil {
			return err
		}
		var f Field
		if f.Name, err = fieldString(fm, "name"); err != nil {
			return err
		}
		if f.Type, err = termFromMap(fm.lookup("type")); err != nil {
			return err
		}
		if s := fm.lookup("span"); !isNull(s) {
			if f.Span, err = spanFromMap(s); err != nil {
				return err
			}
		}
		d.Fields = append(d.Fields, &f)
		return nil
	}); err != nil {
		return d, err
	}
	if err = eachField(m, "attributes", func(v wireValue) error {
		s, err := asString(v, "attribute")
		if err == nil {
			d.Attributes = append(d.Attributes, s)
		}
		return err
	}); err != nil {
		return d, err
	}
	if d.Metric, err = termFromMap(m.lookup("metric")); err != nil {
		return d, err
	}
	if d.LawLHS, err = termFromMap(m.lookup("law_lhs")); err != nil {
		return d, err
	}
	if d.LawRHS, err = termFromMap(m.lookup("law_rhs")); err != nil {
		return d, err
	}
	if (d.LawLHS == nil) != (d.LawRHS == nil) {
		return d, fmt.Errorf("core: law %s needs both sides", d.Name)
	}
	if p := m.lookup("decrease_proof"); !isNull(p) {
		if d.DecreaseProof, err = proofFromMap(p); err != nil {
			return d, err
		}
	}
	if d.ProofBudget, err = fieldUint(m, "proof_budget"); err != nil {
		return d, err
	}
	if d.Solver, err = fieldString(m, "solver"); err != nil {
		return d, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if d.Span, err = spanFromMap(s); err != nil {
			return d, err
		}
	}
	return d, nil
}

func contractFromMap(v wireValue) (*Contract, error) {
	m, err := asMap(v, "contract")
	if err != nil {
		return nil, err
	}
	var c Contract
	if c.Kind, err = fieldString(m, "kind"); err != nil {
		return nil, err
	}
	if c.Text, err = fieldString(m, "text"); err != nil {
		return nil, err
	}
	if f := m.lookup("formula"); !isNull(f) {
		if c.Formula, err = formulaFromMap(f); err != nil {
			return nil, err
		}
	}
	if c.Term, err = termFromMap(m.lookup("term")); err != nil {
		return nil, err
	}
	if g := m.lookup("grade"); !isNull(g) {
		if c.Grade, err = gradeFromMap(g, "contract.grade"); err != nil {
			return nil, err
		}
	}
	if err = eachField(m, "values", func(v wireValue) error {
		s, err := asString(v, "contract value")
		if err == nil {
			c.Values = append(c.Values, s)
		}
		return err
	}); err != nil {
		return nil, err
	}
	if s := m.lookup("span"); !isNull(s) {
		if c.Span, err = spanFromMap(s); err != nil {
			return nil, err
		}
	}
	return &c, nil
}
