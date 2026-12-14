package syntax

import (
	"bytes"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Lex normalizes src to NFC, tokenizes it, and synthesizes NEWLINE, INDENT and
// DEDENT tokens with the offside rule. Comments are retained as tokens.
func Lex(src []byte, file hash.Hash) ([]Token, error) {
	normalized, err := Normalize(src)
	if err != nil {
		if e, ok := err.(*Error); ok {
			e.File, e.Span.File = file, file
		}
		return nil, err
	}
	l := tokenLayout{src: normalized, file: file, out: make([]Token, 0, tokenCapacity(normalized))}
	l.scan()
	if len(l.errs) > 0 {
		return l.out, l.errs.sorted()
	}
	return l.out, nil
}

// lexeme keeps the file hash out of the parser's token stream. Byte offsets
// remain full-width until converted to public spans.
type lexeme struct {
	Text         string
	Line, Column int
	lo, hi       int
	Kind         TokenKind
}

func (t *lexeme) span(file hash.Hash) ir.Span {
	return ir.Span{File: file, Lo: uint32(t.lo), Hi: uint32(t.hi)}
}

func tokenCapacity(src []byte) int { return min(len(src)/3+8, 4096) }

// scan tokenizes the whole source. Lexical and layout errors are recorded
// and scanning resumes after the offending text, so one pass reports every
// error.
func (l *tokenLayout) scan() {
	// Token strings share an immutable copy, independently of File.Source.
	scanTokens(string(l.src), l.file, l)
	l.finish()
}

var keywords = map[string]bool{
	"module": true, "import": true, "where": true, "as": true, "hash": true,
	"effect": true, "handler": true, "data": true, "type": true, "fn": true,
	"let": true, "let0": true, "let1": true, "in": true, "if": true,
	"multishot": true, "oneshot": true,
	"then": true, "else": true, "match": true, "with": true, "case": true,
	"of": true, "op": true, "theorem": true, "lemma": true, "law": true,
	"measure": true, "proof": true, "by": true, "total": true, "partial": true,
	"requires": true, "ensures": true, "decreases": true,
	"termination_by": true, "decreasing_by": true, "allocation": true,
	"stack": true, "flow": true, "constant_time": true, "proof_budget": true,
	"solver": true, "hint": true, "no_race": true, "no_syscall": true,
	"no_alloc": true, "target": true, "abi": true, "align": true,
	"region": true, "borrow": true, "consume": true, "revoke": true,
	"atomic": true, "revise": true, "protocol": true, "session": true,
	"cap": true, "feature": true, "attribute": true, "macro": true,
	"comptime": true, "quote": true, "unquote": true, "synthesize": true,
	"hls": true, "transaction": true, "agent_action": true,
	"crypto_protocol": true, "temporal": true, "bitemporal": true,
	"qos": true, "approx": true, "reliability": true, "fairness": true,
	"shift": true, "lineage": true, "storage": true, "stream": true,
	"analog": true, "mixed": true, "dqc": true, "qec": true,
	"for": true, "all": true, "some": true, "prop": true, "sprop": true,
	"pure": true, "linear": true, "erased": true, "unrestricted": true,
	"true": true, "false": true, "perform": true, "resume": true,
	"drop": true, "inl": true, "inr": true, "tick": true,
	"synchronous": true, "handle": true,
	"min": true, "max": true, "instance": true, "lens": true,
	"SProp": true, "Prop": true, "Type": true,
	"Stream": true, "Array": true, "refl": true, "assume": true,
	"z3": true, "cvc5": true, "both": true, "io": true, "div": true,
	"time": true, "trace": true, "cov": true, "exn": true, "alloc": true,
	"state": true, "net": true, "contract": true, "stm": true,
	"atom": true, "boundcheck_debug": true, "asan_shadow": true,
	"enclave": true, "shader": true, "tla": true, "sess": true,
}

func scanTokens(src string, file hash.Hash, layout *tokenLayout) {
	i, line, col := 0, 1, 1
	for i < len(src) {
		startLo, startLine, startCol := i, line, col
		c := src[i]
		if c == '\n' || c == '\r' {
			if c == '\r' && i+1 < len(src) && src[i+1] == '\n' {
				i++
			}
			i++
			line++
			col = 1
			continue
		}
		if c == ' ' || c == '\t' || c == '\f' || c == '\v' {
			if c == '\t' {
				col = ((col-1)/8+1)*8 + 1
			} else {
				col++
			}
			i++
			continue
		}
		// Comments.
		if c == '/' && i+1 < len(src) && src[i+1] == '/' {
			kind := CommentLine
			if i+2 < len(src) && src[i+2] == '/' {
				kind = CommentDoc
			} else if i+2 < len(src) && src[i+2] == '!' {
				kind = CommentProofNote
			}
			i += 2
			if kind != CommentLine {
				i++
			}
			textStart := i
			for i < len(src) && src[i] != '\n' && src[i] != '\r' {
				i++
			}
			text := strings.TrimRight(src[textStart:i], " \t\r")
			tokKind := TokComment
			if kind == CommentDoc {
				tokKind = TokDocComment
			} else if kind == CommentProofNote {
				tokKind = TokProofNote
			}
			col += i - startLo
			layout.push(lexeme{Kind: tokKind, Text: text, Line: startLine, Column: startCol, lo: startLo, hi: i})
			continue
		}
		if c == '/' && i+1 < len(src) && src[i+1] == '*' {
			depth, j := 1, i+2
			for j < len(src) && depth > 0 {
				if j+1 < len(src) && src[j] == '/' && src[j+1] == '*' {
					depth++
					j += 2
					continue
				}
				if j+1 < len(src) && src[j] == '*' && src[j+1] == '/' {
					depth--
					j += 2
					continue
				}
				if src[j] == '\n' {
					line++
					col = 1
				} else {
					col++
				}
				j++
			}
			if depth != 0 {
				layout.fail(newError("unterminated block comment", startLine, startCol, startLo, file, []string{"*/"}))
				layout.push(lexeme{Kind: TokInvalid, Text: src[i:j], Line: startLine, Column: startCol, lo: startLo, hi: j})
				i = j
				continue
			}
			layout.push(lexeme{Kind: TokComment, Text: src[i+2 : j-2], Line: startLine, Column: startCol, lo: startLo, hi: j})
			i = j
			continue
		}
		// Directives.
		if c == '#' {
			j := i + 1
			for j < len(src) && src[j] != '\n' && src[j] != '\r' {
				j++
			}
			text := strings.TrimRight(src[i+1:j], " \t\r")
			col += j - i
			layout.push(lexeme{Kind: TokDirective, Text: text, Line: startLine, Column: startCol, lo: i, hi: j})
			i = j
			continue
		}
		// Strings and characters.
		if c == '"' || c == '\'' {
			quote := c
			text, j, err := scanQuoted(src, i, quote, file, startLine, startCol)
			if err != nil {
				// Resume at the end of the line: the literal's extent is
				// unknown, and the next line is the likeliest fresh start.
				layout.fail(err)
				for j < len(src) && src[j] != '\n' && src[j] != '\r' {
					j++
				}
				col += utf8.RuneCountInString(src[i:j])
				layout.push(lexeme{Kind: TokInvalid, Text: src[i:j], Line: startLine, Column: startCol, lo: i, hi: j})
				i = j
				continue
			}
			kind := TokString
			if quote == '\'' {
				kind = TokChar
			}
			col += j - i
			layout.push(lexeme{Kind: kind, Text: text, Line: startLine, Column: startCol, lo: i, hi: j})
			i = j
			continue
		}
		if c == '_' && (i+1 == len(src) || identStart(src[i+1:]) == 0 && !identContinues(src[i+1])) {
			// A lone underscore is the wildcard, never a name.
			col++
			layout.push(lexeme{Kind: TokSymbol, Text: "_", Line: startLine, Column: startCol, lo: i, hi: i + 1})
			i++
			continue
		}
		if size := identStart(src[i:]); size != 0 {
			j, extra := identTail(src, i+size)
			extra += size - 1
			kind := TokIdent
			for j+2 < len(src) && src[j] == ':' && src[j+1] == ':' {
				size := identStart(src[j+2:])
				if size == 0 {
					break
				}
				var tailExtra int
				j, tailExtra = identTail(src, j+2+size)
				extra += size - 1 + tailExtra
				kind = TokQIdent
			}
			text := src[i:j]
			if kind == TokIdent && keywords[text] {
				kind = TokKeyword
			}
			col += j - i - extra
			layout.push(lexeme{Kind: kind, Text: text, Line: startLine, Column: startCol, lo: i, hi: j})
			i = j
			continue
		}
		if c >= '0' && c <= '9' {
			j := i
			isFloat := false
			if c == '0' && j+1 < len(src) && (src[j+1] == 'x' || src[j+1] == 'b') {
				base := src[j+1]
				j += 2
				for j < len(src) && ((base == 'x' && isHex(src[j])) || (base == 'b' && (src[j] == '0' || src[j] == '1'))) {
					j++
				}
			} else {
				for j < len(src) && src[j] >= '0' && src[j] <= '9' {
					j++
				}
				if j+1 < len(src) && src[j] == '.' && src[j+1] >= '0' && src[j+1] <= '9' {
					isFloat = true
					j++
					for j < len(src) && src[j] >= '0' && src[j] <= '9' {
						j++
					}
				}
				if j < len(src) && (src[j] == 'e' || src[j] == 'E') {
					k := j + 1
					if k < len(src) && (src[k] == '+' || src[k] == '-') {
						k++
					}
					if k < len(src) && src[k] >= '0' && src[k] <= '9' {
						isFloat = true
						j = k
						for j < len(src) && src[j] >= '0' && src[j] <= '9' {
							j++
						}
					}
				}
			}
			kind := TokInt
			if isFloat {
				kind = TokFloat
			}
			col += j - i
			layout.push(lexeme{Kind: kind, Text: src[i:j], Line: startLine, Column: startCol, lo: i, hi: j})
			i = j
			continue
		}
		if sym := matchSymbol(src[i:]); sym != "" {
			n := len(sym)
			col += n
			layout.push(lexeme{Kind: TokSymbol, Text: sym, Line: startLine, Column: startCol, lo: i, hi: i + n})
			i += n
			continue
		}
		r, size := utf8.DecodeRuneInString(src[i:])
		layout.fail(newError(fmt.Sprintf("unexpected character %q", string(r)), startLine, startCol, i, file, nil))
		layout.push(lexeme{Kind: TokInvalid, Text: src[i : i+size], Line: startLine, Column: startCol, lo: i, hi: i + size})
		col++
		i += size
	}
}

// identContinues reports whether an ASCII byte may continue an identifier
// (digits, primes and the ! ? suffixes).
func identContinues(c byte) bool {
	return c-'0' < 10 || c == '_' || c == '\'' || c == '!' || c == '?'
}

func asciiLetter(c byte) bool { return (c|0x20)-'a' < 26 }

// identStart returns the width of an identifier's first rune, or zero.
// The scanner checks that the suffix is nonempty.
func identStart(s string) int {
	c := s[0]
	if c < utf8.RuneSelf {
		if asciiLetter(c) || c == '_' {
			return 1
		}
		return 0
	}
	r, n := utf8.DecodeRuneInString(s)
	if unicode.IsLetter(r) {
		return n
	}
	return 0
}

// identTail returns the end offset and excess UTF-8 bytes, so columns can
// advance by a rune count without walking the identifier a second time.
func identTail(s string, i int) (end, extra int) {
	for i < len(s) {
		c := s[i]
		if asciiLetter(c) || c-'0' < 10 || c == '_' || c == '\'' || c == '!' || c == '?' {
			i++
			continue
		}
		if c < utf8.RuneSelf {
			break
		}
		r, n := utf8.DecodeRuneInString(s[i:])
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			break
		}
		i += n
		extra += n - 1
	}
	return i, extra
}

func isHex(b byte) bool {
	return b >= '0' && b <= '9' || b >= 'a' && b <= 'f' || b >= 'A' && b <= 'F'
}

func scanQuoted(src string, start int, quote byte, file hash.Hash, line, col int) (string, int, *Error) {
	i := start + 1
	// Source is already validated UTF-8. Unescaped literals can borrow
	// the original bytes instead of decoding and re-encoding each rune.
	for i < len(src) {
		c := src[i]
		if c == quote {
			return src[start+1 : i], i + 1, nil
		}
		if c == '\n' || c == '\r' || c == '\\' {
			break
		}
		i++
	}
	if i == len(src) || src[i] != '\\' {
		return "", i, newError("unterminated literal", line, col, start, file, nil)
	}
	var b strings.Builder
	b.WriteString(src[start+1 : i])
	for i < len(src) {
		c := src[i]
		if c == quote {
			return b.String(), i + 1, nil
		}
		if c == '\n' || c == '\r' {
			return "", i, newError("unterminated literal", line, col, start, file, nil)
		}
		if c != '\\' {
			r, size := utf8.DecodeRuneInString(src[i:])
			b.WriteRune(r)
			i += size
			continue
		}
		i++
		if i >= len(src) {
			return "", i, newError("unterminated escape", line, col, start, file, nil)
		}
		switch src[i] {
		case 'n':
			b.WriteByte('\n')
		case 't':
			b.WriteByte('\t')
		case 'r':
			b.WriteByte('\r')
		case '0':
			b.WriteByte(0)
		case '\\':
			b.WriteByte('\\')
		case '\'':
			b.WriteByte('\'')
		case '"':
			b.WriteByte('"')
		case 'u':
			if i+4 >= len(src) {
				return "", i, newError("incomplete \\u escape", line, col, start, file, []string{"4 hex digits"})
			}
			v, err := strconv.ParseUint(src[i+1:i+5], 16, 32)
			if err != nil {
				return "", i, newError("invalid \\u escape", line, col, start, file, []string{"4 hex digits"})
			}
			r := rune(v)
			i += 4
			if r >= 0xD800 && r <= 0xDBFF && i+6 < len(src) && src[i+1] == '\\' && src[i+2] == 'u' {
				lo, err := strconv.ParseUint(src[i+3:i+7], 16, 32)
				if err == nil && lo >= 0xDC00 && lo <= 0xDFFF {
					r = 0x10000 + (r-0xD800)*0x400 + (rune(lo) - 0xDC00)
					i += 6
				}
			}
			b.WriteRune(r)
		default:
			return "", i, newError(fmt.Sprintf("invalid escape \\%c", src[i]), line, col, start, file, nil)
		}
		i++
	}
	return "", i, newError("unterminated literal", line, col, start, file, nil)
}

var symbolSpells = [...]string{
	"::", ":=", "=>", "->", "||", "**", "&&", "++", "+%", "-%", "*%", "≤", "≥", "≡", "≠", "∈", "∉",
	"∧", "∨", "¬", "∀", "∃", "λ", "Π", "Σ", "⊢", "⇒", "▹", "⌈", "⌉", "←", "→", "∅",
	"<<", ">>", "&", "^",
	"(", ")", "{", "}", "[", "]", "<", ">", "|", ":", "=", "%", "+", "-",
	"*", "/", "!", "?", ".", ",", ";", "@", "#",
}

type symbolTable struct {
	spells [len(symbolSpells)]string
	start  [257]uint8
}

// Group by first byte without changing the order within a group. Longer
// spellings must keep precedence where they share a prefix with a shorter one.
var symbols = func() symbolTable {
	var table symbolTable
	for _, s := range symbolSpells {
		table.start[int(s[0])+1]++
	}
	for i := 1; i < len(table.start); i++ {
		table.start[i] += table.start[i-1]
	}
	next := table.start
	for _, s := range symbolSpells {
		table.spells[next[s[0]]] = s
		next[s[0]]++
	}
	return table
}()

func matchSymbol(src string) string {
	lead := int(src[0])
	for _, s := range symbols.spells[symbols.start[lead]:symbols.start[lead+1]] {
		if len(src) >= len(s) && src[:len(s)] == s {
			return s
		}
	}
	return ""
}

// tokenLayout inserts layout tokens as the scanner emits tokens. A lexical
// error still takes priority over any layout error encountered before it.
type tokenLayout struct {
	src     []byte
	file    hash.Hash
	out     []Token  // initialized by Lex
	compact []lexeme // initialized by Parse instead
	stack   []int
	open    []lexeme // unclosed opening delimiters
	prev    lexeme   // Line == 0 until the first significant token
	errs    ErrorList
	// moduleWhere is the offset of the module header's `where` (-1 after
	// `module` until it is seen; 0 for a file without a header).
	moduleWhere int
}

func (l *tokenLayout) fail(err *Error) { l.errs = append(l.errs, err) }

func (l *tokenLayout) emit(kind TokenKind, text string, lo, hi, line, col int) {
	// In large files, grow geometrically when there's enough source left
	// to make another doubling plausible. Small files use append's policy.
	left := len(l.src) - hi
	if l.out == nil {
		if n := len(l.compact); n == cap(l.compact) && n >= 1024 && left >= n {
			l.compact = slices.Grow(l.compact, n)
		}
		l.compact = append(l.compact, lexeme{Kind: kind, Text: text, Line: line, Column: col, lo: lo, hi: hi})
		return
	}
	if n := len(l.out); n == cap(l.out) && n >= 1024 && left >= n {
		l.out = slices.Grow(l.out, n)
	}
	l.out = append(l.out, Token{
		Kind: kind, Text: text, Line: line, Column: col,
		Span: ir.Span{File: l.file, Lo: uint32(lo), Hi: uint32(hi)},
	})
}

func (l *tokenLayout) push(t lexeme) {
	switch t.Kind {
	case TokComment, TokDocComment, TokProofNote:
		l.emit(t.Kind, t.Text, t.lo, t.hi, t.Line, t.Column)
		return
	case TokInvalid:
		// Tools see the invalid text; the parser only sees the recorded
		// lexical error.
		if l.out != nil {
			l.emit(t.Kind, t.Text, t.lo, t.hi, t.Line, t.Column)
		}
		return
	}
	p := &l.prev
	if p.Line != 0 && t.Line > p.Line && len(l.open) == 0 {
		off := p.hi
		l.emit(TokNewline, "\n", off, off, p.Line, p.Column)
		afterWhere := p.Kind == TokKeyword && p.Text == "where"
		ind := t.Column - 1
		if afterWhere && t.Text != "{" {
			// The module body may start at the header's own column.
			moduleBody := len(l.stack) == 0 && l.moduleWhere == p.lo
			if ind < lineIndent(l.src, p.lo) || ind == lineIndent(l.src, p.lo) && !moduleBody {
				l.fail(newError("expected an indented block after 'where'", t.Line, t.Column, t.lo, l.file, []string{"INDENT", "{"}))
			} else {
				l.stack = append(l.stack, ind)
				l.emit(TokIndent, "", off, off, t.Line, t.Column)
			}
		} else if !afterWhere {
			for len(l.stack) > 0 && ind < l.stack[len(l.stack)-1] {
				l.stack = l.stack[:len(l.stack)-1]
				l.emit(TokDedent, "", off, off, t.Line, t.Column)
			}
		}
	}
	l.emit(t.Kind, t.Text, t.lo, t.hi, t.Line, t.Column)
	if t.Kind == TokKeyword {
		switch {
		case t.Text == "module" && p.Line == 0:
			l.moduleWhere = -1
		case t.Text == "where" && l.moduleWhere == -1:
			l.moduleWhere = t.lo
		}
	}
	if t.Kind == TokSymbol {
		switch t.Text {
		case "(", "[", "{":
			l.open = append(l.open, t)
		case ")", "]", "}":
			if len(l.open) == 0 {
				l.fail(newError("unmatched closing delimiter "+t.Text, t.Line, t.Column, t.lo, l.file, nil))
				break
			}
			o := l.open[len(l.open)-1]
			l.open = l.open[:len(l.open)-1]
			if want := closerOf(o.Text); want != t.Text {
				l.fail(newError(fmt.Sprintf("closing delimiter %s does not match %s at %d:%d", t.Text, o.Text, o.Line, o.Column),
					t.Line, t.Column, t.lo, l.file, []string{want}))
			}
		}
	}
	l.prev = t
}

func closerOf(open string) string {
	switch open {
	case "(":
		return ")"
	case "[":
		return "]"
	}
	return "}"
}

func (l *tokenLayout) finish() {
	for _, o := range l.open {
		l.fail(newError("unclosed delimiter "+o.Text, o.Line, o.Column, o.lo, l.file, []string{closerOf(o.Text)}))
	}
	if p := &l.prev; p.Line != 0 {
		l.emit(TokNewline, "\n", p.hi, p.hi, p.Line, p.Column)
	}
	if len(l.stack) > 0 {
		off := len(l.src)
		line := 1 + bytes.Count(l.src, []byte{'\n'})
		for range l.stack {
			l.emit(TokDedent, "", off, off, line, 1)
		}
	}
}

// lineIndent returns the visual indentation of the line containing off.
func lineIndent(src []byte, off int) int {
	start := off
	for start > 0 && src[start-1] != '\n' {
		start--
	}
	n := 0
	for start < off && (src[start] == ' ' || src[start] == '\t') {
		if src[start] == '\t' {
			n = ((n)/8 + 1) * 8
		} else {
			n++
		}
		start++
	}
	return n
}
