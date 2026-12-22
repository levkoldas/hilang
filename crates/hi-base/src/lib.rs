//! Shared compiler foundation for HILANG:
//! - Concurrent string interning (`Sym` / `Interner`)
//! - Compact 4-byte niche-optimized strongly typed indices (`TermId`, `DeclId`, `BlockId`, …)
//! - Fast SwissTable hash maps (`FastHashMap`, `DetHashMap`) backed by `foldhash`
//! - Shared IR vocabulary (`IrKind`, `Span`, `Mult`, `GradeOp`, `Module`)
//! - Structured JSON diagnostic types and `ResourceBudget`

use std::fmt;
use std::num::NonZeroU32;

use foldhash::fast::{FixedState, RandomState};
use hashbrown::{HashMap, HashSet};
use hi_hash::Hash;
use lasso::{Key, Spur, ThreadedRodeo};
use serde::{Deserialize, Serialize};

pub use index_vec::{Idx, IndexSlice, IndexVec};
pub use smallvec::{SmallVec, smallvec};

/// Fast non-cryptographic SwissTable map using `foldhash`.
pub type FastHashMap<K, V> = HashMap<K, V, RandomState>;
/// Fast non-cryptographic SwissTable set using `foldhash`.
pub type FastHashSet<K> = HashSet<K, RandomState>;
/// Deterministic SwissTable map (fixed seed) for reproducible single-thread passes.
/// Note: never rely on map iteration order for observable compiler output — sort keys!
pub type DetHashMap<K, V> = HashMap<K, V, FixedState>;
/// Deterministic SwissTable set.
pub type DetHashSet<K> = HashSet<K, FixedState>;

#[inline]
pub fn det_map<K, V>() -> DetHashMap<K, V> {
    HashMap::with_hasher(FixedState::with_seed(0x9E37_79B9_7F4A_7C15))
}

#[inline]
pub fn det_map_with_capacity<K, V>(cap: usize) -> DetHashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FixedState::with_seed(0x9E37_79B9_7F4A_7C15))
}

#[inline]
pub fn det_set<K>() -> DetHashSet<K> {
    HashSet::with_hasher(FixedState::with_seed(0x9E37_79B9_7F4A_7C15))
}

/// Compact 4-byte interned symbol handle (`Option<Sym>` is also 4 bytes via `NonZeroU32` niche).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Sym(Spur);

impl Sym {
    #[inline]
    pub fn as_u32(self) -> u32 {
        self.0.into_usize() as u32
    }

    #[inline]
    pub fn from_u32(v: u32) -> Option<Self> {
        Spur::try_from_usize(v as usize).map(Self)
    }
}

impl fmt::Debug for Sym {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sym({})", self.as_u32())
    }
}

/// Thread-safe string interner shared across parallel compiler phases.
pub struct Interner {
    rodeo: ThreadedRodeo<Spur, RandomState>,
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}

impl Interner {
    pub fn new() -> Self {
        Self {
            rodeo: ThreadedRodeo::with_hasher(RandomState::default()),
        }
    }

    #[inline]
    pub fn intern(&self, s: &str) -> Sym {
        Sym(self.rodeo.get_or_intern(s))
    }

    #[inline]
    pub fn intern_static(&self, s: &'static str) -> Sym {
        Sym(self.rodeo.get_or_intern_static(s))
    }

    #[inline]
    pub fn get(&self, s: &str) -> Option<Sym> {
        self.rodeo.get(s).map(Sym)
    }

    #[inline]
    pub fn resolve(&self, sym: Sym) -> &str {
        self.rodeo.resolve(&sym.0)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rodeo.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rodeo.is_empty()
    }
}

/// Defines a 4-byte strongly-typed index backed by `NonZeroU32` (stored as `idx + 1`)
/// so `Option<Name>` is guaranteed to be 4 bytes via niche optimization!
#[macro_export]
macro_rules! define_compact_id {
    ($(#[$meta:meta])* $vis:vis struct $name:ident;) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(transparent)]
        $vis struct $name(NonZeroU32);

        impl $name {
            pub const MAX_RAW: u32 = u32::MAX - 1;

            #[inline]
            pub const fn from_u32(idx: u32) -> Self {
                assert!(idx < u32::MAX, "compact id overflow");
                // SAFETY: idx < u32::MAX guarantees idx + 1 != 0.
                Self(unsafe { NonZeroU32::new_unchecked(idx + 1) })
            }

            #[inline]
            pub const fn as_u32(self) -> u32 {
                self.0.get() - 1
            }

            #[inline]
            pub const fn as_usize(self) -> usize {
                (self.0.get() - 1) as usize
            }
        }

        impl $crate::Idx for $name {
            #[inline]
            fn from_usize(idx: usize) -> Self {
                Self::from_u32(u32::try_from(idx).expect("compact id usize overflow"))
            }

            #[inline]
            fn index(self) -> usize {
                self.as_usize()
            }
        }

        impl From<usize> for $name {
            #[inline]
            fn from(v: usize) -> Self {
                <Self as $crate::Idx>::from_usize(v)
            }
        }

        impl From<$name> for usize {
            #[inline]
            fn from(v: $name) -> usize {
                v.as_usize()
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.as_u32())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.as_u32())
            }
        }
    };
}

define_compact_id! {
    /// Arena index of a CORE `Term`.
    pub struct TermId;
}
define_compact_id! {
    /// Index of a top-level `Decl` in a module.
    pub struct DeclId;
}
define_compact_id! {
    /// Index of a MIR `Function` in a module.
    pub struct FuncId;
}
define_compact_id! {
    /// Index of a MIR basic `Block` in a function.
    pub struct BlockId;
}
define_compact_id! {
    /// Index of a MIR instruction in a function/block.
    pub struct InstId;
}
define_compact_id! {
    /// Virtual or physical register identifier.
    pub struct VRegId;
}
define_compact_id! {
    /// Index of a Value-Graph node in `hi-vg`.
    pub struct VgNodeId;
}
define_compact_id! {
    /// Index of an e-node / e-class in the backend ægraph.
    pub struct ENodeId;
}
define_compact_id! {
    /// Index of a symbolic `bv::Expr` node in `hi-bv`.
    pub struct BvExprId;
}

/// Stable 64-bit node identifier used in serialized CORE terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct NodeId(pub u64);

/// Compiler IR stage classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum IrKind {
    Surf = 0,
    Core = 1,
    Elab = 2,
    Mir = 3,
    Lir = 4,
    Obj = 5,
}

impl IrKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Surf => "SURF",
            Self::Core => "CORE",
            Self::Elab => "ELAB",
            Self::Mir => "MIR",
            Self::Lir => "LIR",
            Self::Obj => "OBJ",
        }
    }
}

impl fmt::Display for IrKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Byte span `[lo, hi)` inside NFC-normalized source file `file`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct Span {
    pub file: Hash,
    pub lo: u32,
    pub hi: u32,
}

impl Span {
    pub const ZERO: Self = Self {
        file: Hash::ZERO,
        lo: 0,
        hi: 0,
    };

    #[inline]
    pub const fn new(file: Hash, lo: u32, hi: u32) -> Self {
        Self { file, lo, hi }
    }

    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        let file = if self.file.is_zero() { other.file } else { self.file };
        let lo = if self.lo <= other.lo { self.lo } else { other.lo };
        let hi = if self.hi >= other.hi { self.hi } else { other.hi };
        Self { file, lo, hi }
    }
}

/// Quantitative Type Theory (QTT) binder multiplicity: `0` (erased), `1` (linear), `ω` (unrestricted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Mult {
    Erased = 0,
    Linear = 1,
    #[default]
    Unrestricted = 2,
}

impl Mult {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Erased),
            1 => Some(Self::Linear),
            2 => Some(Self::Unrestricted),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Erased => "0",
            Self::Linear => "1",
            Self::Unrestricted => "ω",
        }
    }

    /// Semiring multiplication in `{0, 1, ω}`.
    #[inline]
    pub const fn mul(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Erased, _) | (_, Self::Erased) => Self::Erased,
            (Self::Linear, other) | (other, Self::Linear) => other,
            (Self::Unrestricted, Self::Unrestricted) => Self::Unrestricted,
        }
    }

    /// Semiring addition in `{0, 1, ω}`.
    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Erased, other) | (other, Self::Erased) => other,
            _ => Self::Unrestricted,
        }
    }
}

impl fmt::Display for Mult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Ordered semiring resource grade operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum GradeOp {
    #[default]
    Zero = 0,
    One = 1,
    Inf = 2,
    Add = 3,
    Mul = 4,
    Ceil = 5,
    Min = 6,
    Max = 7,
    Var = 8,
    Literal = 255,
}

impl GradeOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Zero),
            1 => Some(Self::One),
            2 => Some(Self::Inf),
            3 => Some(Self::Add),
            4 => Some(Self::Mul),
            5 => Some(Self::Ceil),
            6 => Some(Self::Min),
            7 => Some(Self::Max),
            8 => Some(Self::Var),
            255 => Some(Self::Literal),
            _ => None,
        }
    }
}

/// Content-addressed encoded IR module payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Module {
    pub ir: IrKind,
    pub data: Vec<u8>,
    pub hash: Hash,
}

impl Module {
    pub fn new(ir: IrKind, data: Vec<u8>) -> Self {
        let hash = Hash::bytes(&data);
        Self { ir, data, hash }
    }
}

/// Explicit convergence / resource telemetry budget (Axiom A15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ResourceBudget {
    pub limit: u64,
    pub used: u64,
}

impl ResourceBudget {
    #[inline]
    pub const fn new(limit: u64) -> Self {
        Self { limit, used: 0 }
    }

    #[inline]
    pub fn consume(&mut self, amount: u64) -> bool {
        self.used = self.used.saturating_add(amount);
        self.limit == 0 || self.used <= self.limit
    }

    #[inline]
    pub const fn exhausted(&self) -> bool {
        self.limit != 0 && self.used > self.limit
    }
}

/// Diagnostic severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
    Info,
}

/// Human- and agent-readable source span with 1-based line/column and byte offsets.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DiagSpan {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub lo: u32,
    pub hi: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Fact {
    pub kind: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEdit {
    pub span: DiagSpan,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fix {
    pub title: String,
    pub edits: Vec<TextEdit>,
}

/// Structured JSON diagnostic emitted by all HILANG tools (Axiom A1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: String,
    pub span: DiagSpan,
    pub message: String,
    pub facts: Vec<Fact>,
    pub fixes: Vec<Fix>,
}

impl Diagnostic {
    pub fn error(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            code: code.into(),
            span: DiagSpan::default(),
            message: message.into(),
            facts: Vec::new(),
            fixes: Vec::new(),
        }
    }

    pub fn canonicalize(&mut self) {
        self.facts.sort();
        self.fixes.sort_by(|a, b| a.title.cmp(&b.title));
    }
}

/// Maps NFC-normalized byte offsets to 1-based `(line, col)` positions.
///
/// - [`Self::line_col`] / [`Self::diag_line_col`] count Unicode scalar values
///   (`\t` = 1 code point) per specification §7.1 for structured JSON diagnostics.
/// - [`Self::layout_line_col`] expands `\t` to 8-space tab stops for offside layout.
#[derive(Debug, Clone)]
pub struct LineIndex {
    line_starts: Vec<u32>,
}

impl LineIndex {
    pub fn new(src: &str) -> Self {
        let mut starts = vec![0u32];
        let bytes = src.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'\r' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    starts.push(i as u32);
                }
                b'\n' => {
                    i += 1;
                    starts.push(i as u32);
                }
                _ => i += 1,
            }
        }
        Self { line_starts: starts }
    }

    #[inline]
    fn line_slice<'a>(&self, src: &'a str, byte_offset: u32) -> (u32, &'a str) {
        let mut end = (byte_offset as usize).min(src.len());
        while end > 0 && !src.is_char_boundary(end) {
            end -= 1;
        }
        let clamped = end as u32;
        let line_idx = match self.line_starts.binary_search(&clamped) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let start = self.line_starts[line_idx] as usize;
        let slice = src.get(start..end).unwrap_or("");
        ((line_idx + 1) as u32, slice)
    }

    /// Returns 1-based `(line, col)` where `col` counts Unicode scalar values
    /// (`\t` counts as 1 code point) per specification §7.1.
    #[inline]
    pub fn line_col(&self, src: &str, byte_offset: u32) -> (u32, u32) {
        self.diag_line_col(src, byte_offset)
    }

    /// Returns 1-based `(line, col)` for §7.1 JSON diagnostics (Unicode code-point
    /// columns, counting `\t` as 1 code point).
    pub fn diag_line_col(&self, src: &str, byte_offset: u32) -> (u32, u32) {
        let (line, slice) = self.line_slice(src, byte_offset);
        let col = (slice.chars().count() + 1) as u32;
        (line, col)
    }

    /// Returns 1-based `(line, col)` using 8-space tab stops for offside layout.
    pub fn layout_line_col(&self, src: &str, byte_offset: u32) -> (u32, u32) {
        let (line, slice) = self.line_slice(src, byte_offset);
        let mut col = 1u32;
        for ch in slice.chars() {
            if ch == '\t' {
                col = ((col - 1) / 8 + 1) * 8 + 1;
            } else {
                col += 1;
            }
        }
        (line, col)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_ids_are_niche_optimized_4_bytes() {
        assert_eq!(size_of::<TermId>(), 4);
        assert_eq!(size_of::<Option<TermId>>(), 4);
        assert_eq!(size_of::<BlockId>(), 4);
        assert_eq!(size_of::<Option<BlockId>>(), 4);
        assert_eq!(size_of::<Sym>(), 4);
        assert_eq!(size_of::<Option<Sym>>(), 4);
    }

    #[test]
    fn interner_roundtrip() {
        let interner = Interner::new();
        let a = interner.intern("hello");
        let b = interner.intern("hello");
        let c = interner.intern("world");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(interner.resolve(a), "hello");
        assert_eq!(interner.resolve(c), "world");
    }

    #[test]
    fn line_index_handles_crlf_unicode_and_tabs() {
        let src = "a\tb\r\nc\nd";
        let idx = LineIndex::new(src);
        // §7.1 diagnostic columns count Unicode code points (`\t` = 1).
        assert_eq!(idx.line_col(src, 0), (1, 1));
        assert_eq!(idx.line_col(src, 2), (1, 3));
        assert_eq!(idx.diag_line_col(src, 2), (1, 3));
        assert_eq!(idx.line_col(src, 5), (2, 1)); // 'c'
        assert_eq!(idx.line_col(src, 7), (3, 1)); // 'd'

        // Offside layout columns expand `\t` to 8-space tab stops.
        assert_eq!(idx.layout_line_col(src, 0), (1, 1));
        assert_eq!(idx.layout_line_col(src, 2), (1, 9)); // after \t -> tab stop 9
        assert_eq!(idx.layout_line_col(src, 5), (2, 1));
        assert_eq!(idx.layout_line_col(src, 7), (3, 1));

        // Multibyte UTF-8 characters count as 1 code point each.
        let uni = "α\t⇒x";
        let uidx = LineIndex::new(uni);
        // 'α' is 2 bytes, '\t' is 1 byte, '⇒' is 3 bytes -> 'x' starts at byte 6.
        assert_eq!(uidx.diag_line_col(uni, 6), (1, 4));
        assert_eq!(uidx.layout_line_col(uni, 6), (1, 10));
    }
}
