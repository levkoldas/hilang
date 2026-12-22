//! UTF-8 validation and Unicode Normalization Form C (NFC) with an ASCII fast path.

use hi_hash::Hash;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::errors::{SyntaxError, line_column};

/// Validates UTF-8 and returns `src` in Unicode Normalization Form C (NFC).
/// Spans in tokens and CST nodes always refer to the normalized bytes.
pub fn normalize(src: &[u8]) -> Result<Vec<u8>, SyntaxError> {
    // Fast path: pure ASCII is valid UTF-8 and already NFC.
    if src.is_ascii() {
        return Ok(src.to_vec());
    }
    let text = match std::str::from_utf8(src) {
        Ok(s) => s,
        Err(err) => {
            let lo = err.valid_up_to();
            let hi = lo + err.error_len().unwrap_or(1);
            let (line, col) = line_column(src, lo);
            return Err(SyntaxError::new_span(
                "invalid UTF-8 sequence",
                line,
                col,
                lo,
                hi,
                Hash::ZERO,
                &[],
            ));
        }
    };
    // Fast path: valid UTF-8 that UAX #15 quick-check proves is already NFC.
    if is_nfc_quick(text.chars()) == IsNormalized::Yes {
        return Ok(src.to_vec());
    }
    let mut out = String::with_capacity(text.len());
    out.extend(text.nfc());
    Ok(out.into_bytes())
}
