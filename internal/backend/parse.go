package backend

import (
	"fmt"
	"strconv"
	"strings"
)

var (
	opByName   = reverseNames(opNames[:])
	condByName = reverseNames(condNames[:])
)

func reverseNames(names []string) map[string]uint8 {
	m := make(map[string]uint8, len(names))
	for i, n := range names {
		if n != "" {
			m[n] = uint8(i)
		}
	}
	return m
}

// ParseFunction parses the canonical text (*Function).String produces.
func ParseFunction(text string) (*Function, error) {
	rest := strings.TrimSuffix(text, "\n")
	fn := &Function{}
	var lists parsedLists
	var cur *Block
	var insts []Inst
	var inlineEnds [32]int
	ends := inlineEnds[:0]
	for n := 0; ; n++ {
		line, tail, more := strings.Cut(rest, "\n")
		p := lineParser{s: line}
		var err error
		switch {
		case n == 0:
			err = p.header(fn)
		case n == 1:
			err = p.facts(&fn.Facts)
		case strings.HasPrefix(line, "block "):
			if cur == nil {
				blocks := 1 + strings.Count(rest, "\nblock ")
				blockCap := min(blocks, 128)
				fn.Blocks = make([]Block, 0, blockCap)
				if blockCap > cap(ends) {
					ends = make([]int, 0, blockCap)
				}
				// Canonical blocks have a header and a terminator. This
				// bounded estimate does not constrain what the parser accepts.
				rows := strings.Count(rest, "\n") + 1
				insts = make([]Inst, 0, min(4096, max(0, rows-2*blocks), len(rest)/14))
			} else {
				ends = append(ends, len(insts))
			}
			fn.Blocks = append(fn.Blocks, Block{})
			cur = &fn.Blocks[len(fn.Blocks)-1]
			err = p.block(cur)
		case cur == nil:
			err = fmt.Errorf("instruction outside a block")
		case strings.HasPrefix(line, "  "):
			p.pos = 2
			err = p.instOrTerm(&cur.Term, &insts, &lists)
		default:
			err = fmt.Errorf("unexpected line %q", line)
		}
		if err == nil && p.pos != len(p.s) {
			err = fmt.Errorf("trailing text %q", p.s[p.pos:])
		}
		if err != nil {
			return nil, fmt.Errorf("backend: parse: line %d: %s", n+1, err)
		}
		if !more {
			if n == 0 {
				return nil, fmt.Errorf("backend: parse: line 1: missing facts")
			}
			if cur != nil {
				ends = append(ends, len(insts))
			}
			// Publish rows only after insts stops growing. Appending to
			// one block must not overwrite its neighbor.
			start := 0
			for i, end := range ends {
				if start != end {
					fn.Blocks[i].Insts = insts[start:end:end]
				}
				start = end
			}
			return fn, nil
		}
		rest = tail
	}
}

// parseSlab portions out independently appendable rows. A new slab
// replaces only the unused tail; previously published rows stay valid.
type parseSlab[T any] struct {
	free []T
	next int
}

func (s *parseSlab[T]) take(n int) []T {
	if n > len(s.free) {
		size := max(n, s.next)
		s.free = make([]T, size)
		s.next = min(2*size, 256)
	}
	row := s.free[:0:n]
	s.free = s.free[n:]
	return row
}

type parsedLists struct {
	args parseSlab[Value]
	phis parseSlab[PhiArg]
}

type lineParser struct {
	s   string
	pos int
}

func (p *lineParser) lit(s string) error {
	if !strings.HasPrefix(p.s[p.pos:], s) {
		return p.expected(s)
	}
	p.pos += len(s)
	return nil
}

// Keep error formatting out of the inlined prefix check.
//
//go:noinline
func (p *lineParser) expected(s string) error {
	return fmt.Errorf("expected %q at column %d", s, p.pos+1)
}

func (p *lineParser) peek(s string) bool { return strings.HasPrefix(p.s[p.pos:], s) }

func (p *lineParser) quoted() (string, error) {
	s := p.s[p.pos:]
	// The printer usually emits plain ASCII in double quotes. Borrow
	// those bytes directly; let strconv handle all other literal forms.
	if len(s) != 0 && s[0] == '"' {
		for i := 1; i < len(s); i++ {
			b := s[i]
			if b == '"' {
				p.pos += i + 1
				return s[1:i], nil
			}
			if b == '\\' || b >= 0x80 || b == '\n' {
				break
			}
		}
	}
	q, err := strconv.QuotedPrefix(s)
	if err != nil {
		return "", fmt.Errorf("expected quoted string at column %d", p.pos+1)
	}
	p.pos += len(q)
	return strconv.Unquote(q)
}

// word reads up to the next byte in stop or the end of the line.
func (p *lineParser) word(stop string) string {
	s := p.s[p.pos:]
	end := len(s)
	switch len(stop) {
	case 0:
	case 1:
		if i := strings.IndexByte(s, stop[0]); i >= 0 {
			end = i
		}
	case 2:
		for i := range len(s) {
			if b := s[i]; b == stop[0] || b == stop[1] {
				end = i
				break
			}
		}
	default:
		if i := strings.IndexAny(s, stop); i >= 0 {
			end = i
		}
	}
	p.pos += end
	return s[:end]
}

// shortDecimal consumes a complete decimal token of at most nine digits.
// It leaves the position alone on a miss so strconv sees the whole token.
func (p *lineParser) shortDecimal(stop string) (int64, bool) {
	s := p.s[p.pos:]
	if len(s) == 0 {
		return 0, false
	}
	first := 0
	if s[0] == '-' {
		first = 1
	}
	var n int64
	i := first
	for ; i < len(s); i++ {
		digit := s[i] - '0'
		if digit > 9 {
			if len(stop) == 0 || s[i] != stop[0] && (len(stop) == 1 || s[i] != stop[1]) {
				return 0, false
			}
			break
		}
		if i-first == 9 {
			return 0, false
		}
		n = n*10 + int64(digit)
	}
	if i == first {
		return 0, false
	}
	p.pos += i
	if first != 0 {
		n = -n
	}
	return n, true
}

func (p *lineParser) int(stop string) (int, error) {
	if n, ok := p.shortDecimal(stop); ok {
		return int(n), nil
	}
	w := p.word(stop)
	n, err := strconv.Atoi(w)
	if err != nil {
		return 0, fmt.Errorf("bad integer %q", w)
	}
	return n, nil
}

func (p *lineParser) bool(prefix string) (bool, error) {
	if err := p.lit(prefix); err != nil {
		return false, err
	}
	w := p.word(" ")
	b, err := strconv.ParseBool(w)
	if err != nil {
		return false, fmt.Errorf("bad boolean %q", w)
	}
	return b, nil
}

func (p *lineParser) ints(prefix string) ([]int, error) {
	if err := p.lit(prefix); err != nil {
		return nil, err
	}
	var xs []int
	for !p.peek("]") {
		if len(xs) > 0 {
			if err := p.lit(","); err != nil {
				return nil, err
			}
		}
		x, err := p.int(",]")
		if err != nil {
			return nil, err
		}
		xs = append(xs, x)
	}
	p.pos++
	return xs, nil
}

func (p *lineParser) header(fn *Function) (err error) {
	if err = p.lit("func "); err != nil {
		return err
	}
	if fn.Name, err = p.quoted(); err != nil {
		return err
	}
	if err = p.lit(" ("); err != nil {
		return err
	}
	for !p.peek(")") {
		if len(fn.Params) > 0 {
			if err = p.lit(", "); err != nil {
				return err
			}
		}
		c, err := p.class(",)")
		if err != nil {
			return err
		}
		fn.Params = append(fn.Params, c)
	}
	if err = p.lit(") -> "); err != nil {
		return err
	}
	if fn.Result, err = p.class(" "); err != nil || !p.peek(" cabi ") {
		return err
	}
	c := &CConv{}
	if c.Locs, err = p.ints(" cabi locs=["); err != nil {
		return err
	}
	if err = p.lit(" stack="); err != nil {
		return err
	}
	if c.Stack, err = p.int(" "); err != nil {
		return err
	}
	if c.Results, err = p.ints(" results=["); err != nil {
		return err
	}
	if err = p.lit(" retbuf="); err != nil {
		return err
	}
	if c.RetBuf, err = p.int(" "); err != nil {
		return err
	}
	if err = p.lit(" vec="); err != nil {
		return err
	}
	c.VectorArgs, err = p.int("")
	fn.C = c
	return err
}

// classNames are the text forms of the parameter and result classes.
var classNames = [...]string{ClassInt: "int", ClassFloat: "float"}

func (p *lineParser) class(stop string) (Class, error) {
	w := p.word(stop)
	for c, name := range classNames {
		if w == name {
			return Class(c), nil
		}
	}
	return 0, fmt.Errorf("bad class %q", w)
}

func (p *lineParser) facts(f *Facts) (err error) {
	if err = p.lit("facts "); err != nil {
		return err
	}
	if f.Pure, err = p.bool("pure="); err != nil {
		return err
	}
	if err = p.lit(" "); err != nil {
		return err
	}
	if f.OpenRow, err = p.bool("open="); err != nil {
		return err
	}
	if err = p.lit(" effects=["); err != nil {
		return err
	}
	for !p.peek("]") {
		if len(f.Effects) > 0 {
			if err = p.lit(","); err != nil {
				return err
			}
		}
		e, err := p.quoted()
		if err != nil {
			return err
		}
		f.Effects = append(f.Effects, e)
	}
	if err = p.lit("] slots={"); err != nil {
		return err
	}
	for !p.peek("}") {
		if f.EvidenceSlots == nil {
			f.EvidenceSlots = map[string]int{}
		} else if err = p.lit(","); err != nil {
			return err
		}
		k, err := p.quoted()
		if err != nil {
			return err
		}
		if err = p.lit(":"); err != nil {
			return err
		}
		v, err := p.int(",}")
		if err != nil {
			return err
		}
		f.EvidenceSlots[k] = v
	}
	if err = p.lit("} const="); err != nil {
		return err
	}
	if w := p.word(" "); w != "_" {
		c, err := strconv.ParseUint(w, 10, 64)
		if err != nil {
			return fmt.Errorf("bad constant %q", w)
		}
		f.Constant = &c
	}
	for _, field := range []struct {
		prefix string
		dst    *[]int
	}{{"cold=[", &f.ColdPaths}, {"secret=[", &f.Secret}, {"flowsecret=[", &f.FlowSecret}} {
		if err = p.lit(" "); err != nil {
			return err
		}
		if *field.dst, err = p.ints(field.prefix); err != nil {
			return err
		}
	}
	if err = p.lit(" "); err != nil {
		return err
	}
	if f.NoAlloc, err = p.bool("noalloc="); err != nil {
		return err
	}
	if err = p.lit(" size="); err != nil {
		return err
	}
	f.SizeBudget, err = p.int("")
	return err
}

func (p *lineParser) block(b *Block) (err error) {
	if err = p.lit("block "); err != nil {
		return err
	}
	if b.Label, err = p.quoted(); err != nil {
		return err
	}
	if p.peek(" cold") {
		p.pos += len(" cold")
		b.Cold = true
	}
	if p.peek(" hot") {
		p.pos += len(" hot")
		b.Hot = true
	}
	return p.lit(":")
}

func (p *lineParser) value(stop string) (Value, error) {
	if p.pos == len(p.s) {
		return Value{}, fmt.Errorf("expected value at column %d", p.pos+1)
	}
	switch p.s[p.pos] {
	case '_':
		p.pos++
		return Value{}, nil
	case '[':
		if !p.peek("[sp+") {
			break
		}
		p.pos += len("[sp+")
		n, err := p.int("]")
		if err != nil {
			return Value{}, err
		}
		return Value{Kind: StackSlot, ID: n}, p.lit("]")
	case '#':
		p.pos++
		if n, ok := p.shortDecimal(stop); ok {
			return Value{Kind: Immediate, Imm: uint64(n)}, nil
		}
		w := p.word(stop)
		n, err := strconv.ParseInt(w, 10, 64)
		if err != nil {
			return Value{}, fmt.Errorf("bad immediate %q", w)
		}
		return Value{Kind: Immediate, Imm: uint64(n)}, nil
	case 'v':
		p.pos++
		n, err := p.int(stop)
		if err != nil {
			return Value{}, err
		}
		return Value{Kind: VReg, ID: n}, nil
	}
	return Value{}, fmt.Errorf("expected value at column %d", p.pos+1)
}

func (p *lineParser) cond(name string) (Cond, error) {
	c, ok := condByName[name]
	if !ok {
		return 0, fmt.Errorf("unknown condition %q", name)
	}
	return Cond(c), nil
}

func (p *lineParser) instOrTerm(t *Term, insts *[]Inst, lists *parsedLists) (err error) {
	name := p.word(" ")
	if err = p.lit(" "); err != nil {
		return err
	}
	switch {
	case name == "ret" || name == "exit":
		t.Kind = TermReturn
		if name == "exit" {
			t.Kind = TermExit
		}
		t.Value, err = p.value(" ")
		return err
	case name == "br":
		t.Kind = TermBranch
		t.Then, err = p.quoted()
		return err
	case strings.HasPrefix(name, "if."):
		t.Kind = TermIf
		if t.Cmp, err = p.cond(name[3:]); err != nil {
			return err
		}
		if t.A, err = p.value(" "); err != nil {
			return err
		}
		if err = p.lit(" "); err != nil {
			return err
		}
		if t.B, err = p.value(" "); err != nil {
			return err
		}
		if err = p.lit(" "); err != nil {
			return err
		}
		if t.Then, err = p.quoted(); err != nil {
			return err
		}
		if err = p.lit(" "); err != nil {
			return err
		}
		t.Else, err = p.quoted()
		return err
	}
	var inst Inst
	// Opcode names may contain dots (region.enter); a condition suffix
	// follows the last one.
	op, ok := opByName[name]
	if !ok {
		dot := strings.LastIndexByte(name, '.')
		if dot < 0 {
			return fmt.Errorf("unknown opcode %q", name)
		}
		if op, ok = opByName[name[:dot]]; !ok {
			return fmt.Errorf("unknown opcode %q", name[:dot])
		}
		if inst.Cmp, err = p.cond(name[dot+1:]); err != nil {
			return err
		}
	}
	inst.Op = Opcode(op)
	for i, dst := range [...]*Value{&inst.Dst, &inst.A, &inst.B, &inst.C, &inst.D} {
		if i > 0 {
			if err = p.lit(" "); err != nil {
				return err
			}
		}
		if *dst, err = p.value(" "); err != nil {
			return err
		}
	}
	if p.peek(" @") {
		p.pos += 2
		if inst.Target, err = p.quoted(); err != nil {
			return err
		}
	}
	if p.peek(" (") {
		p.pos += 2
		rest := p.s[p.pos:]
		if end := strings.IndexByte(rest, ')'); end > 0 {
			inst.Args = lists.args.take(min(1+strings.Count(rest[:end], " "), 256))
		}
		for !p.peek(")") {
			if len(inst.Args) > 0 {
				if err = p.lit(" "); err != nil {
					return err
				}
			}
			v, err := p.value(" )")
			if err != nil {
				return err
			}
			inst.Args = append(inst.Args, v)
		}
		p.pos++
	}
	if p.peek(" [") {
		p.pos += 2
		inst.Phi = []PhiArg{}
		if !p.peek("]") {
			// A quoted label can contain ", "; the count is only a hint.
			inst.Phi = lists.phis.take(min(1+strings.Count(p.s[p.pos:], ", "), 256))
		}
		for !p.peek("]") {
			if len(inst.Phi) > 0 {
				if err = p.lit(", "); err != nil {
					return err
				}
			}
			pred, err := p.quoted()
			if err != nil {
				return err
			}
			if err = p.lit(": "); err != nil {
				return err
			}
			v, err := p.value(",]")
			if err != nil {
				return err
			}
			inst.Phi = append(inst.Phi, PhiArg{Pred: pred, Value: v})
		}
		p.pos++
	}
	*insts = append(*insts, inst)
	return nil
}
