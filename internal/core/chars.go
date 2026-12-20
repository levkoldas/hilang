package core

import (
	"fmt"
	"unicode/utf8"
)

// Char is a Unicode scalar value: a code point in 0–0x10FFFF outside the
// surrogates 0xD800–0xDFFF. A Char is one word holding its code point,
// so characters compare as integers (=, ≠, <, ≤, >, ≥ order them by code
// point) and have no arithmetic; char_code and char_of_code convert to
// and from Int.

// charLiteral is the scalar value a character literal's text denotes:
// exactly one scalar.
func charLiteral(text string) (rune, error) {
	r, size := utf8.DecodeRuneInString(text)
	if size == 0 || size != len(text) || r == utf8.RuneError && size == 1 {
		return 0, fmt.Errorf("a character literal holds exactly one Unicode scalar value, not %q", text)
	}
	return r, nil
}

// isChar reports whether ty is the Char type.
func isChar(ty *Term) bool {
	ty = unwrapComputation(ty)
	return ty != nil && ty.Kind == KCon && ty.Name == "Char" && len(ty.Args) == 0
}
