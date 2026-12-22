//! Value-graph representation, compact `VgOp` enum, interned text labels,
//! structural hash-consing via `hashbrown::HashTable` + `foldhash`, and
//! canonical `HILVG1` LEB128 binary encoding/decoding.

use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::LazyLock;

use foldhash::fast::FixedState;
use hashbrown::HashTable;
use hi_base::{Interner, SmallVec, Sym, VgNodeId};
use thiserror::Error;

/// Canonical binary magic prefix for encoded HILANG value graphs.
pub const MAGIC: &[u8; 6] = b"HILVG1";

/// Process-wide concurrent string interner for value-graph text labels and
/// extension opcodes.
static INTERNER: LazyLock<Interner> = LazyLock::new(Interner::new);

/// Pre-interned symbol for `"w"` (world-typed `gamma`, `mu`, `eta`, `choice`).
pub static SYM_W: LazyLock<Sym> = LazyLock::new(|| INTERNER.intern_static("w"));
/// Pre-interned symbol for `"get"` (atomic load).
pub static SYM_GET: LazyLock<Sym> = LazyLock::new(|| INTERNER.intern_static("get"));
/// Pre-interned symbol for `"fill:"` (vector fill).
pub static SYM_FILL: LazyLock<Sym> = LazyLock::new(|| INTERNER.intern_static("fill:"));
/// Pre-interned symbol for `"copy:"` (vector copy).
pub static SYM_COPY: LazyLock<Sym> = LazyLock::new(|| INTERNER.intern_static("copy:"));

/// Interns a non-empty string into the value-graph interner.
#[inline]
pub fn intern_sym(s: &str) -> Sym {
    INTERNER.intern(s)
}

/// Interns an optional text label (`""` maps to `None`).
#[inline]
pub fn intern_text(s: &str) -> Option<Sym> {
    if s.is_empty() {
        None
    } else {
        Some(INTERNER.intern(s))
    }
}

/// Resolves an interned symbol to its `&'static str`.
#[inline]
pub fn resolve_sym(sym: Sym) -> &'static str {
    INTERNER.resolve(sym)
}

/// Resolves an optional text label to its `&'static str` (`None` -> `""`).
#[inline]
pub fn resolve_text(text: Option<Sym>) -> &'static str {
    match text {
        Some(sym) => INTERNER.resolve(sym),
        None => "",
    }
}

/// Returns whether `text` is the world marker `"w"`.
#[inline]
pub fn is_world_text(text: Option<Sym>) -> bool {
    text == Some(*SYM_W)
}

/// Returns `Some(*SYM_W)` when `world` is true, else `None`.
#[inline]
pub fn world_text(world: bool) -> Option<Sym> {
    if world { Some(*SYM_W) } else { None }
}

/// Compact value-graph opcode covering all standard MIR/VG operations without
/// string comparisons on hot paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum VgOp {
    // Pure integer arithmetic & bitwise
    Add,
    Sub,
    Mul,
    MulHi,
    UMulHi,
    And,
    Or,
    Xor,
    Shl,
    Sar,
    Shr,
    AndNot,
    // Integer comparisons
    SetEq,
    SetNe,
    SetLt,
    SetLe,
    SetGt,
    SetGe,
    // Bit counts
    Popcnt,
    Clz,
    Ctz,
    // IEEE-754 binary64
    FAdd,
    FSub,
    FMul,
    FDiv,
    FSqrt,
    FEq,
    FNe,
    FLt,
    FLe,
    IToF,
    FToI,
    // Pure at arity 2, effect over world at arity 5
    Div,
    Mod,
    AddCk,
    SubCk,
    MulCk,
    // Structural / leaf nodes
    Param,
    Const,
    None,
    World0,
    Entry,
    FuncAddr,
    Argv,
    DataAddr,
    Gamma,
    Mu,
    Eta,
    Choice,
    Outcome,
    // Memory, calls & effects
    Load,
    LoadB,
    Store,
    StoreB,
    SlotLoad,
    SlotStore,
    CallV,
    CallR,
    Call,
    CallI,
    Atomic,
    Alloc,
    Vector,
    IDiv,
    Proj,
    HeapReset,
    RegionExit,
    FreeTop,
    // Any non-standard / extension opcode
    Other(Sym),
}

impl VgOp {
    /// Parses a wire/MIR opcode name into a compact [`VgOp`].
    #[inline]
    pub fn from_name(name: &str) -> Self {
        match name {
            "add" => Self::Add,
            "sub" => Self::Sub,
            "mul" => Self::Mul,
            "mulhi" => Self::MulHi,
            "umulhi" => Self::UMulHi,
            "and" => Self::And,
            "or" => Self::Or,
            "xor" => Self::Xor,
            "shl" => Self::Shl,
            "sar" => Self::Sar,
            "shr" => Self::Shr,
            "andn" => Self::AndNot,
            "seteq" => Self::SetEq,
            "setne" => Self::SetNe,
            "setlt" => Self::SetLt,
            "setle" => Self::SetLe,
            "setgt" => Self::SetGt,
            "setge" => Self::SetGe,
            "popcnt" => Self::Popcnt,
            "clz" => Self::Clz,
            "ctz" => Self::Ctz,
            "fadd" => Self::FAdd,
            "fsub" => Self::FSub,
            "fmul" => Self::FMul,
            "fdiv" => Self::FDiv,
            "fsqrt" => Self::FSqrt,
            "feq" => Self::FEq,
            "fne" => Self::FNe,
            "flt" => Self::FLt,
            "fle" => Self::FLe,
            "itof" => Self::IToF,
            "ftoi" => Self::FToI,
            "div" => Self::Div,
            "mod" => Self::Mod,
            "addck" => Self::AddCk,
            "subck" => Self::SubCk,
            "mulck" => Self::MulCk,
            "param" => Self::Param,
            "const" => Self::Const,
            "none" => Self::None,
            "world0" => Self::World0,
            "entry" => Self::Entry,
            "funcaddr" => Self::FuncAddr,
            "argv" => Self::Argv,
            "dataaddr" => Self::DataAddr,
            "gamma" => Self::Gamma,
            "mu" => Self::Mu,
            "eta" => Self::Eta,
            "choice" => Self::Choice,
            "outcome" => Self::Outcome,
            "load" => Self::Load,
            "loadb" => Self::LoadB,
            "store" => Self::Store,
            "storeb" => Self::StoreB,
            "slotload" => Self::SlotLoad,
            "slotstore" => Self::SlotStore,
            "callv" => Self::CallV,
            "callr" => Self::CallR,
            "call" => Self::Call,
            "calli" => Self::CallI,
            "atomic" => Self::Atomic,
            "alloc" => Self::Alloc,
            "vector" => Self::Vector,
            "idiv" => Self::IDiv,
            "proj" => Self::Proj,
            "heapreset" => Self::HeapReset,
            "regionexit" => Self::RegionExit,
            "freetop" => Self::FreeTop,
            other => Self::Other(intern_sym(other)),
        }
    }

    /// Canonical wire/MIR opcode name.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::MulHi => "mulhi",
            Self::UMulHi => "umulhi",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Shl => "shl",
            Self::Sar => "sar",
            Self::Shr => "shr",
            Self::AndNot => "andn",
            Self::SetEq => "seteq",
            Self::SetNe => "setne",
            Self::SetLt => "setlt",
            Self::SetLe => "setle",
            Self::SetGt => "setgt",
            Self::SetGe => "setge",
            Self::Popcnt => "popcnt",
            Self::Clz => "clz",
            Self::Ctz => "ctz",
            Self::FAdd => "fadd",
            Self::FSub => "fsub",
            Self::FMul => "fmul",
            Self::FDiv => "fdiv",
            Self::FSqrt => "fsqrt",
            Self::FEq => "feq",
            Self::FNe => "fne",
            Self::FLt => "flt",
            Self::FLe => "fle",
            Self::IToF => "itof",
            Self::FToI => "ftoi",
            Self::Div => "div",
            Self::Mod => "mod",
            Self::AddCk => "addck",
            Self::SubCk => "subck",
            Self::MulCk => "mulck",
            Self::Param => "param",
            Self::Const => "const",
            Self::None => "none",
            Self::World0 => "world0",
            Self::Entry => "entry",
            Self::FuncAddr => "funcaddr",
            Self::Argv => "argv",
            Self::DataAddr => "dataaddr",
            Self::Gamma => "gamma",
            Self::Mu => "mu",
            Self::Eta => "eta",
            Self::Choice => "choice",
            Self::Outcome => "outcome",
            Self::Load => "load",
            Self::LoadB => "loadb",
            Self::Store => "store",
            Self::StoreB => "storeb",
            Self::SlotLoad => "slotload",
            Self::SlotStore => "slotstore",
            Self::CallV => "callv",
            Self::CallR => "callr",
            Self::Call => "call",
            Self::CallI => "calli",
            Self::Atomic => "atomic",
            Self::Alloc => "alloc",
            Self::Vector => "vector",
            Self::IDiv => "idiv",
            Self::Proj => "proj",
            Self::HeapReset => "heapreset",
            Self::RegionExit => "regionexit",
            Self::FreeTop => "freetop",
            Self::Other(sym) => resolve_sym(sym),
        }
    }

    /// Whether `hi_bv::eval_op` can fold this opcode at any arity.
    #[inline]
    pub const fn is_pure_op(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Sub
                | Self::Mul
                | Self::MulHi
                | Self::UMulHi
                | Self::And
                | Self::Or
                | Self::Xor
                | Self::Shl
                | Self::Sar
                | Self::AndNot
                | Self::SetEq
                | Self::SetNe
                | Self::SetLt
                | Self::SetLe
                | Self::SetGt
                | Self::SetGe
                | Self::Popcnt
                | Self::Clz
                | Self::Ctz
                | Self::FAdd
                | Self::FSub
                | Self::FMul
                | Self::FDiv
                | Self::FSqrt
                | Self::FEq
                | Self::FNe
                | Self::FLt
                | Self::FLe
                | Self::IToF
                | Self::FToI
        )
    }

    /// Whether a node applying `self` to `arity` operands is a pure foldable
    /// operation: `div`, `mod`, `addck`, `subck`, `mulck` are pure only at
    /// arity 2 (otherwise effects over the world).
    #[inline]
    pub const fn is_pure_node(self, arity: usize) -> bool {
        match self {
            Self::Div | Self::Mod | Self::AddCk | Self::SubCk | Self::MulCk => arity == 2,
            _ => self.is_pure_op(),
        }
    }

    /// Whether swapping the two operands of a binary operation preserves semantics.
    #[inline]
    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Mul
                | Self::MulHi
                | Self::UMulHi
                | Self::And
                | Self::Or
                | Self::Xor
                | Self::SetEq
                | Self::SetNe
                | Self::FAdd
                | Self::FMul
                | Self::FEq
                | Self::FNe
        )
    }

    /// Whether `self` is a structural/leaf op that gamma factoring never
    /// distributes over.
    #[inline]
    pub const fn is_structural(self) -> bool {
        matches!(
            self,
            Self::Gamma
                | Self::Mu
                | Self::Eta
                | Self::Const
                | Self::Param
                | Self::World0
                | Self::None
                | Self::Entry
                | Self::Argv
                | Self::DataAddr
                | Self::FuncAddr
                | Self::Outcome
                | Self::Choice
        )
    }

    /// Whether `x op 0 == x` for binary `self`.
    #[inline]
    pub const fn has_zero_right_identity(self) -> bool {
        matches!(
            self,
            Self::Add | Self::Sub | Self::Or | Self::Xor | Self::Shl | Self::Shr | Self::Sar
        )
    }
}

/// Returns the index of the first of the two operands of an `op` node with
/// `arity` operands that commute, or `None`: both operands of a commutative
/// pure op, and the two arguments (after the world) of a checked add/mul.
#[inline]
pub const fn commuted_pair(op: VgOp, arity: usize) -> Option<usize> {
    if arity == 2 && op.is_commutative() {
        Some(0)
    } else if arity == 5 && matches!(op, VgOp::AddCk | VgOp::MulCk) {
        Some(1)
    } else if arity == 2 && matches!(op, VgOp::AddCk | VgOp::MulCk) {
        Some(0)
    } else {
        None
    }
}

/// Reports whether an effect `(op, imm, text)` writes no memory: a checked
/// arithmetic op or division over the world, or a vector reduction/fold.
#[inline]
pub fn memory_neutral(op: VgOp, imm: u64, text: Option<Sym>) -> bool {
    match op {
        VgOp::AddCk | VgOp::SubCk | VgOp::MulCk | VgOp::Div | VgOp::Mod | VgOp::IDiv => true,
        VgOp::Vector => {
            if imm != 0 {
                return false;
            }
            let s = resolve_text(text);
            s.starts_with("reduce-") || s.starts_with("fold-")
        }
        _ => false,
    }
}

/// Inline operand list (up to 4 operands with zero heap allocation).
pub type KidList = SmallVec<[VgNodeId; 4]>;

/// One value-graph node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub op: VgOp,
    pub imm: u64,
    pub text: Option<Sym>,
    pub kids: KidList,
}

impl Node {
    /// Creates a node with `imm = 0`, `text = None`, and empty operands.
    #[inline]
    pub fn new(op: VgOp) -> Self {
        Self {
            op,
            imm: 0,
            text: None,
            kids: KidList::new(),
        }
    }

    /// Creates a node with immediate `imm`.
    #[inline]
    pub fn with_imm(op: VgOp, imm: u64) -> Self {
        Self {
            op,
            imm,
            text: None,
            kids: KidList::new(),
        }
    }

    /// Creates a node with operands `kids`.
    #[inline]
    pub fn with_kids(op: VgOp, kids: impl Into<KidList>) -> Self {
        Self {
            op,
            imm: 0,
            text: None,
            kids: kids.into(),
        }
    }

    /// Creates a node with all fields specified.
    #[inline]
    pub fn full(op: VgOp, imm: u64, text: Option<Sym>, kids: impl Into<KidList>) -> Self {
        Self {
            op,
            imm,
            text,
            kids: kids.into(),
        }
    }

    /// Returns the text label as a string slice (`""` when absent).
    #[inline]
    pub fn text_str(&self) -> &'static str {
        resolve_text(self.text)
    }

    /// Returns whether this node is world-typed (`text == "w"`).
    #[inline]
    pub fn is_world(&self) -> bool {
        is_world_text(self.text)
    }
}

/// Fixed deterministic `foldhash` state for structural hash-consing.
const HASH_STATE: FixedState = FixedState::with_seed(0x9E37_79B9_7F4A_7C15);

#[inline]
pub(crate) fn hash_header(op: VgOp, imm: u64, text: Option<Sym>, arity: usize) -> u64 {
    let mut h = HASH_STATE.build_hasher();
    op.hash(&mut h);
    imm.hash(&mut h);
    text.hash(&mut h);
    (arity as u32).hash(&mut h);
    h.finish()
}

#[inline]
pub(crate) fn hash_node_fields(op: VgOp, imm: u64, text: Option<Sym>, kids: &[VgNodeId]) -> u64 {
    let mut h = HASH_STATE.build_hasher();
    op.hash(&mut h);
    imm.hash(&mut h);
    text.hash(&mut h);
    (kids.len() as u32).hash(&mut h);
    for &k in kids {
        k.hash(&mut h);
    }
    h.finish()
}

/// Hash-consed value graph; `mu` placeholders make it cyclic.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    index: HashTable<VgNodeId>,
}

impl Graph {
    /// Creates an empty value graph.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty value graph with pre-allocated capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            index: HashTable::with_capacity(cap),
        }
    }

    /// Number of nodes in the graph.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns whether the graph has no nodes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns a reference to node `id`.
    #[inline]
    pub fn node(&self, id: VgNodeId) -> &Node {
        &self.nodes[id.as_usize()]
    }

    /// Returns the node equal to `n`, inserting it when new.
    #[inline]
    pub fn add(&mut self, n: Node) -> VgNodeId {
        let h = hash_node_fields(n.op, n.imm, n.text, &n.kids);
        if let Some(&id) = self.index.find(h, |&id| self.nodes[id.as_usize()] == n) {
            return id;
        }
        let id = VgNodeId::from_u32(
            u32::try_from(self.nodes.len()).expect("value graph exceeded u32::MAX nodes"),
        );
        self.nodes.push(n);
        let nodes = &self.nodes;
        self.index.insert_unique(h, id, |&other| {
            let nd = &nodes[other.as_usize()];
            hash_node_fields(nd.op, nd.imm, nd.text, &nd.kids)
        });
        id
    }

    /// Convenience builder: adds `(op, imm, text, kids)` to the graph.
    #[inline]
    pub fn add_node(
        &mut self,
        op: VgOp,
        imm: u64,
        text: Option<Sym>,
        kids: &[VgNodeId],
    ) -> VgNodeId {
        let h = hash_node_fields(op, imm, text, kids);
        if let Some(&id) = self.index.find(h, |&id| {
            let nd = &self.nodes[id.as_usize()];
            nd.op == op && nd.imm == imm && nd.text == text && nd.kids.as_slice() == kids
        }) {
            return id;
        }
        let id = VgNodeId::from_u32(
            u32::try_from(self.nodes.len()).expect("value graph exceeded u32::MAX nodes"),
        );
        self.nodes.push(Node {
            op,
            imm,
            text,
            kids: SmallVec::from_slice(kids),
        });
        let nodes = &self.nodes;
        self.index.insert_unique(h, id, |&other| {
            let nd = &nodes[other.as_usize()];
            hash_node_fields(nd.op, nd.imm, nd.text, &nd.kids)
        });
        id
    }

    /// Adds a placeholder node whose operands are set later by [`Self::patch`];
    /// never shared by [`Self::add`].
    #[inline]
    pub fn placeholder(&mut self, op: VgOp, imm: u64, text: Option<Sym>) -> VgNodeId {
        let id = VgNodeId::from_u32(
            u32::try_from(self.nodes.len()).expect("value graph exceeded u32::MAX nodes"),
        );
        self.nodes.push(Node {
            op,
            imm,
            text,
            kids: KidList::new(),
        });
        id
    }

    /// Sets the operands of placeholder `id`.
    #[inline]
    pub fn patch(&mut self, id: VgNodeId, kids: impl Into<KidList>) {
        self.nodes[id.as_usize()].kids = kids.into();
    }

    /// Extracts the subgraph of nodes reachable from `roots` in original node
    /// order, returning `(subgraph, mapped_roots)`. The returned graph has no
    /// construction index (intended for proving and encoding).
    pub fn reachable(&self, roots: &[VgNodeId]) -> (Graph, Vec<VgNodeId>) {
        let mut id_map: Vec<Option<VgNodeId>> = vec![None; self.nodes.len()];
        let mut stack: Vec<VgNodeId> = roots.to_vec();
        while let Some(x) = stack.pop() {
            if id_map[x.as_usize()].is_some() {
                continue;
            }
            id_map[x.as_usize()] = Some(VgNodeId::from_u32(0));
            stack.extend_from_slice(&self.nodes[x.as_usize()].kids);
        }
        let mut out_nodes = Vec::new();
        for (i, slot) in id_map.iter_mut().enumerate() {
            if slot.is_some() {
                let nid = VgNodeId::from_u32(out_nodes.len() as u32);
                *slot = Some(nid);
                out_nodes.push(self.nodes[i].clone());
            }
        }
        for nd in &mut out_nodes {
            for k in &mut nd.kids {
                *k = id_map[k.as_usize()].expect("reachable kid mapped");
            }
        }
        let mapped = roots
            .iter()
            .map(|r| id_map[r.as_usize()].expect("root mapped"))
            .collect();
        (
            Graph {
                nodes: out_nodes,
                index: HashTable::new(),
            },
            mapped,
        )
    }

    /// Canonical `HILVG1` varint encoding of this graph.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MAGIC.len() + 12 * self.nodes.len());
        out.extend_from_slice(MAGIC);
        append_uvarint(&mut out, self.nodes.len() as u64);
        for nd in &self.nodes {
            let op_s = nd.op.as_str();
            append_uvarint(&mut out, op_s.len() as u64);
            out.extend_from_slice(op_s.as_bytes());
            append_uvarint(&mut out, nd.imm);
            let txt = resolve_text(nd.text);
            append_uvarint(&mut out, txt.len() as u64);
            out.extend_from_slice(txt.as_bytes());
            append_uvarint(&mut out, nd.kids.len() as u64);
            for &k in &nd.kids {
                append_uvarint(&mut out, k.as_u32() as u64);
            }
        }
        out
    }

    /// Canonical `HILVG1` proof payload: encoded graph followed by the two
    /// unsigned varint root IDs `a` and `b`.
    pub fn encode_proof(&self, a: VgNodeId, b: VgNodeId) -> Vec<u8> {
        let mut out = self.encode();
        append_uvarint(&mut out, a.as_u32() as u64);
        append_uvarint(&mut out, b.as_u32() as u64);
        out
    }

    /// Rebuilds the hash-consing index (keeping the first occurrence of any
    /// duplicate node). Useful after mutating `nodes` directly.
    pub fn rebuild_index(&mut self) {
        self.index.clear();
        self.index.reserve(self.nodes.len(), |&id| {
            let nd = &self.nodes[id.as_usize()];
            hash_node_fields(nd.op, nd.imm, nd.text, &nd.kids)
        });
        for i in 0..self.nodes.len() {
            let id = VgNodeId::from_u32(i as u32);
            let h = {
                let nd = &self.nodes[i];
                hash_node_fields(nd.op, nd.imm, nd.text, &nd.kids)
            };
            let dup = self
                .index
                .find(h, |&other| self.nodes[other.as_usize()] == self.nodes[i])
                .is_some();
            if !dup {
                let nodes = &self.nodes;
                self.index.insert_unique(h, id, |&other| {
                    let nd = &nodes[other.as_usize()];
                    hash_node_fields(nd.op, nd.imm, nd.text, &nd.kids)
                });
            }
        }
    }
}

/// Errors returned by `HILVG1` binary graph decoding.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DecodeError {
    #[error("vg: bad magic")]
    BadMagic,
    #[error("vg: bad node count")]
    BadNodeCount,
    #[error("vg: truncated graph")]
    Truncated,
    #[error("vg: invalid utf-8")]
    InvalidUtf8,
}

/// Errors returned by [`verify_proof`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum VerifyError {
    #[error(transparent)]
    Decode(#[from] DecodeError),
    #[error("truncated value-graph roots")]
    TruncatedRoots,
    #[error("bad value-graph roots")]
    BadRoots,
    #[error("value graphs not proved equal")]
    NotEqual,
}

/// Appends an unsigned LEB128 varint to `out`.
#[inline]
pub fn append_uvarint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decodes one unsigned LEB128 varint from `b`, returning `(value, rest)`.
#[inline]
pub fn read_uvarint(b: &[u8]) -> Option<(u64, &[u8])> {
    let first = *b.first()?;
    if first < 0x80 {
        return Some((first as u64, &b[1..]));
    }
    if let Some(&second) = b.get(1)
        && second < 0x80
    {
        let v = ((first & 0x7f) as u64) | ((second as u64) << 7);
        return Some((v, &b[2..]));
    }
    let mut x: u64 = 0;
    let mut shift: u32 = 0;
    for (i, &byte) in b.iter().enumerate() {
        if i == 9 {
            if byte > 1 {
                return None; // overflow
            }
            return Some((x | ((byte as u64) << 63), &b[10..]));
        }
        if byte < 0x80 {
            return Some((x | ((byte as u64) << shift), &b[i + 1..]));
        }
        x |= ((byte & 0x7f) as u64) << shift;
        shift += 7;
    }
    None
}

/// Decodes a canonical `HILVG1` graph from `bytes`, returning `(graph, rest)`.
pub fn decode(bytes: &[u8]) -> Result<(Graph, &[u8]), DecodeError> {
    decode_graph(bytes, true)
}

/// Internal decoder that optionally skips building the construction hash-cons
/// index (proof replay only reads nodes).
pub(crate) fn decode_graph(mut b: &[u8], build_index: bool) -> Result<(Graph, &[u8]), DecodeError> {
    if b.len() < MAGIC.len() || &b[..MAGIC.len()] != MAGIC {
        return Err(DecodeError::BadMagic);
    }
    b = &b[MAGIC.len()..];
    let (count_u64, rest) = read_uvarint(b).ok_or(DecodeError::BadNodeCount)?;
    b = rest;
    if count_u64 > b.len() as u64 || count_u64 > VgNodeId::MAX_RAW as u64 {
        return Err(DecodeError::BadNodeCount);
    }
    let count = count_u64 as usize;
    let mut nodes = Vec::with_capacity(count);
    let mut index: HashTable<VgNodeId> = if build_index {
        HashTable::with_capacity(count)
    } else {
        HashTable::new()
    };

    for i in 0..count {
        let (op_len_u64, rest) = read_uvarint(b).ok_or(DecodeError::Truncated)?;
        b = rest;
        if op_len_u64 > b.len() as u64 {
            return Err(DecodeError::Truncated);
        }
        let op_len = op_len_u64 as usize;
        let op_str = std::str::from_utf8(&b[..op_len]).map_err(|_| DecodeError::InvalidUtf8)?;
        let op = VgOp::from_name(op_str);
        b = &b[op_len..];

        let (imm, rest) = read_uvarint(b).ok_or(DecodeError::Truncated)?;
        b = rest;

        let (text_len_u64, rest) = read_uvarint(b).ok_or(DecodeError::Truncated)?;
        b = rest;
        if text_len_u64 > b.len() as u64 {
            return Err(DecodeError::Truncated);
        }
        let text_len = text_len_u64 as usize;
        let text_str =
            std::str::from_utf8(&b[..text_len]).map_err(|_| DecodeError::InvalidUtf8)?;
        let text = intern_text(text_str);
        b = &b[text_len..];

        let (k_u64, rest) = read_uvarint(b).ok_or(DecodeError::Truncated)?;
        b = rest;
        if k_u64 > b.len() as u64 {
            return Err(DecodeError::Truncated);
        }
        let k = k_u64 as usize;
        let mut kids = KidList::with_capacity(k);
        for _ in 0..k {
            let (kid_u64, rest) = read_uvarint(b).ok_or(DecodeError::Truncated)?;
            b = rest;
            if kid_u64 >= count_u64 {
                return Err(DecodeError::Truncated);
            }
            kids.push(VgNodeId::from_u32(kid_u64 as u32));
        }

        let nd = Node {
            op,
            imm,
            text,
            kids,
        };
        if build_index {
            let h = hash_node_fields(nd.op, nd.imm, nd.text, &nd.kids);
            let dup = index
                .find(h, |&other| nodes[other.as_usize()] == nd)
                .is_some();
            nodes.push(nd);
            if !dup {
                let id = VgNodeId::from_u32(i as u32);
                index.insert_unique(h, id, |&other| {
                    let o = &nodes[other.as_usize()];
                    hash_node_fields(o.op, o.imm, o.text, &o.kids)
                });
            }
        } else {
            nodes.push(nd);
        }
    }

    Ok((Graph { nodes, index }, b))
}

/// Encodes `g` and roots `(a, b)` into a canonical `HILVG1` proof payload.
#[inline]
pub fn encode_proof(g: &Graph, a: VgNodeId, b: VgNodeId) -> Vec<u8> {
    g.encode_proof(a, b)
}

/// Replays a canonical `HILVG1` graph proof: an encoded graph followed by two
/// unsigned varint root IDs with no trailing bytes.
pub fn verify_proof(payload: &[u8], budget: usize) -> Result<(), VerifyError> {
    let (g, rest) = decode_graph(payload, false)?;
    let (ra, rest) = read_uvarint(rest).ok_or(VerifyError::TruncatedRoots)?;
    let (rb, rest) = read_uvarint(rest).ok_or(VerifyError::TruncatedRoots)?;
    if !rest.is_empty() || ra >= g.nodes.len() as u64 || rb >= g.nodes.len() as u64 {
        return Err(VerifyError::BadRoots);
    }
    if !crate::prove(
        &g,
        VgNodeId::from_u32(ra as u32),
        VgNodeId::from_u32(rb as u32),
        budget,
    ) {
        return Err(VerifyError::NotEqual);
    }
    Ok(())
}
