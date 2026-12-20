package cert

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// A tensor-equal claim states that the matrix expression the backend's
// tensor e-graph extracted equals the expression the program wrote. Its
// payload is the two expressions, one per line, over the expression's
// leaves (matrices Lᵢ, scalars Sᵢ):
//
//	e ::= L<i> | +(e,e) | -(e,e) | *(e,e) | T(e) | k(S<i>,e)
//
// The checker decides the claim: both sides are normalized in the free
// algebra of the leaves with an involution T (transposition) over the
// commutative ring Z/2^64 of the elements and scalars — products expanded
// into sums of words, transpositions pushed onto the leaves (T(ab) =
// TbTa, T(a ± b) = Ta ± Tb, T(ka) = kTa, TTa = a), scalars commuted out —
// and the normal forms must be equal. Every step is an identity of
// matrices over a commutative ring, so equal normal forms are equal
// matrices for every shape at which both sides are defined. No rule name
// is trusted: any rewrite the e-graph makes is checked by what it computes.

// maxTensorTerms bounds the monomials of a normal form.
const maxTensorTerms = 1 << 14

// tterm is a monomial: a coefficient, the sorted scalars and a word of
// leaves (2·i for Lᵢ, 2·i + 1 for its transpose).
type tterm struct {
	coef    uint64
	scalars []int
	word    []int
}

func (t tterm) key() string {
	var b strings.Builder
	for _, s := range t.scalars {
		b.WriteString(strconv.Itoa(s))
		b.WriteByte('.')
	}
	b.WriteByte('|')
	for _, w := range t.word {
		b.WriteString(strconv.Itoa(w))
		b.WriteByte('.')
	}
	return b.String()
}

type tpoly map[string]tterm

func (p tpoly) add(t tterm) error {
	k := t.key()
	if cur, ok := p[k]; ok {
		t.coef += cur.coef
	}
	if t.coef == 0 {
		delete(p, k)
		return nil
	}
	p[k] = t
	if len(p) > maxTensorTerms {
		return errors.New("tensor normal form too large")
	}
	return nil
}

func checkTensorEqual(payload []byte) error {
	lhs, rhs, ok := strings.Cut(string(payload), "\n")
	if !ok {
		return errors.New("a tensor-equal claim is two expressions")
	}
	a, err := tensorNormal(lhs)
	if err != nil {
		return err
	}
	b, err := tensorNormal(rhs)
	if err != nil {
		return err
	}
	if len(a) != len(b) {
		return fmt.Errorf("tensor expressions %s and %s differ", lhs, rhs)
	}
	for k, t := range a {
		if u, ok := b[k]; !ok || u.coef != t.coef {
			return fmt.Errorf("tensor expressions %s and %s differ", lhs, rhs)
		}
	}
	return nil
}

func tensorNormal(src string) (tpoly, error) {
	p := &tparser{src: src}
	n, err := p.expr()
	if err != nil {
		return nil, err
	}
	if p.pos != len(p.src) {
		return nil, fmt.Errorf("trailing tensor expression input %q", p.src[p.pos:])
	}
	return n, nil
}

type tparser struct {
	src string
	pos int
}

func (p *tparser) expect(c byte) error {
	if p.pos >= len(p.src) || p.src[p.pos] != c {
		return fmt.Errorf("tensor expression: expected %q at %d", c, p.pos)
	}
	p.pos++
	return nil
}

func (p *tparser) index() (int, error) {
	start := p.pos
	for p.pos < len(p.src) && p.src[p.pos] >= '0' && p.src[p.pos] <= '9' {
		p.pos++
	}
	n, err := strconv.Atoi(p.src[start:p.pos])
	if err != nil || n > 1<<20 {
		return 0, fmt.Errorf("tensor expression: bad index at %d", start)
	}
	return n, nil
}

func (p *tparser) args(n int) ([]tpoly, error) {
	if err := p.expect('('); err != nil {
		return nil, err
	}
	out := make([]tpoly, n)
	for i := range out {
		if i > 0 {
			if err := p.expect(','); err != nil {
				return nil, err
			}
		}
		e, err := p.expr()
		if err != nil {
			return nil, err
		}
		out[i] = e
	}
	return out, p.expect(')')
}

func (p *tparser) expr() (tpoly, error) {
	if p.pos >= len(p.src) {
		return nil, errors.New("tensor expression: unexpected end")
	}
	c := p.src[p.pos]
	p.pos++
	switch c {
	case 'L':
		i, err := p.index()
		if err != nil {
			return nil, err
		}
		t := tterm{coef: 1, word: []int{2 * i}}
		return tpoly{t.key(): t}, nil
	case '+', '-', '*':
		a, err := p.args(2)
		if err != nil {
			return nil, err
		}
		out := tpoly{}
		switch c {
		case '+', '-':
			for _, t := range a[0] {
				if err := out.add(t); err != nil {
					return nil, err
				}
			}
			for _, t := range a[1] {
				if c == '-' {
					t.coef = -t.coef
				}
				if err := out.add(t); err != nil {
					return nil, err
				}
			}
		case '*':
			for _, x := range a[0] {
				for _, y := range a[1] {
					s := append(slices.Clone(x.scalars), y.scalars...)
					slices.Sort(s)
					if err := out.add(tterm{coef: x.coef * y.coef, scalars: s, word: append(slices.Clone(x.word), y.word...)}); err != nil {
						return nil, err
					}
				}
			}
		}
		return out, nil
	case 'T':
		a, err := p.args(1)
		if err != nil {
			return nil, err
		}
		out := tpoly{}
		for _, t := range a[0] {
			w := make([]int, len(t.word))
			for i, x := range t.word {
				w[len(w)-1-i] = x ^ 1
			}
			if err := out.add(tterm{coef: t.coef, scalars: t.scalars, word: w}); err != nil {
				return nil, err
			}
		}
		return out, nil
	case 'k':
		if err := p.expect('('); err != nil {
			return nil, err
		}
		if err := p.expect('S'); err != nil {
			return nil, err
		}
		s, err := p.index()
		if err != nil {
			return nil, err
		}
		if err := p.expect(','); err != nil {
			return nil, err
		}
		a, err := p.expr()
		if err != nil {
			return nil, err
		}
		if err := p.expect(')'); err != nil {
			return nil, err
		}
		out := tpoly{}
		for _, t := range a {
			sc := append(slices.Clone(t.scalars), s)
			slices.Sort(sc)
			if err := out.add(tterm{coef: t.coef, scalars: sc, word: t.word}); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	return nil, fmt.Errorf("tensor expression: unexpected %q at %d", c, p.pos-1)
}
