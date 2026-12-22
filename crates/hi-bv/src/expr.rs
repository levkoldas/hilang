//! Compact arena-allocated 64-bit bit-vector DAG (`ExprArena` / `BvExprId`),
//! ergonomic `Arc`-backed `Expr` builder, LEB128+`opRef` binary codec,
//! concrete evaluation, canonicalization, and structural equivalence.

use std::fmt;
use std::sync::Arc;

use foldhash::fast::FixedState;
use hashbrown::HashMap;
use index_vec::{Idx, IndexVec};
use thiserror::Error;

use crate::ops::{mul_hi_signed, mul_hi_unsigned};

pub(crate) type DetHashMap<K, V> = HashMap<K, V, FixedState>;

#[inline]
pub(crate) fn det_map<K, V>() -> DetHashMap<K, V> {
    HashMap::with_hasher(FixedState::with_seed(0x9E37_79B9_7F4A_7C15))
}

#[inline]
pub(crate) fn det_map_with_capacity<K, V>(cap: usize) -> DetHashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FixedState::with_seed(0x9E37_79B9_7F4A_7C15))
}

/// Wire opcode for DAG back-references in binary encoding (never stored in a node).
pub const OP_REF: u8 = 19;
/// Total number of wire opcodes (including `OP_REF`).
pub const OP_COUNT: u8 = 29;
/// Maximum decoding recursion depth.
pub const MAX_DECODE_DEPTH: usize = 1 << 12; // 4096
/// Maximum variable ID accepted by the binary decoder.
pub const MAX_DECODE_VAR_ID: u64 = 1 << 20;

/// Bit-vector expression opcode. Discriminants match the exact binary wire format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Op {
    Const = 0,
    Var = 1,
    Add = 2,
    Sub = 3,
    Mul = 4,
    And = 5,
    Or = 6,
    Xor = 7,
    Shl = 8,
    Sar = 9,
    Not = 10,
    SetEq = 11,
    SetNe = 12,
    SetLt = 13,
    SetLe = 14,
    SetGt = 15,
    SetGe = 16,
    SelectNZ = 17,
    MulHi = 18,
    // 19 is wire-only OP_REF
    Ctz = 20,
    Lshr = 21,
    Andn = 22,
    Clz = 23,
    Popcnt = 24,
    UMulHi = 25,
    ShlVar = 26,
    SarVar = 27,
    LshrVar = 28,
}

impl Op {
    /// Converts a wire byte (excluding `OP_REF`) into an `Op`.
    #[inline]
    pub const fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Const),
            1 => Some(Self::Var),
            2 => Some(Self::Add),
            3 => Some(Self::Sub),
            4 => Some(Self::Mul),
            5 => Some(Self::And),
            6 => Some(Self::Or),
            7 => Some(Self::Xor),
            8 => Some(Self::Shl),
            9 => Some(Self::Sar),
            10 => Some(Self::Not),
            11 => Some(Self::SetEq),
            12 => Some(Self::SetNe),
            13 => Some(Self::SetLt),
            14 => Some(Self::SetLe),
            15 => Some(Self::SetGt),
            16 => Some(Self::SetGe),
            17 => Some(Self::SelectNZ),
            18 => Some(Self::MulHi),
            20 => Some(Self::Ctz),
            21 => Some(Self::Lshr),
            22 => Some(Self::Andn),
            23 => Some(Self::Clz),
            24 => Some(Self::Popcnt),
            25 => Some(Self::UMulHi),
            26 => Some(Self::ShlVar),
            27 => Some(Self::SarVar),
            28 => Some(Self::LshrVar),
            _ => None,
        }
    }

    /// Number of child operands for this opcode.
    #[inline]
    pub const fn arity(self) -> usize {
        match self {
            Self::Const | Self::Var => 0,
            Self::Shl | Self::Sar | Self::Lshr | Self::Not | Self::Ctz | Self::Clz | Self::Popcnt => {
                1
            }
            Self::SelectNZ => 3,
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::And
            | Self::Or
            | Self::Xor
            | Self::Andn
            | Self::SetEq
            | Self::SetNe
            | Self::SetLt
            | Self::SetLe
            | Self::SetGt
            | Self::SetGe
            | Self::MulHi
            | Self::UMulHi
            | Self::ShlVar
            | Self::SarVar
            | Self::LshrVar => 2,
        }
    }

    /// Whether swapping the two operands preserves semantics.
    #[inline]
    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Mul
                | Self::And
                | Self::Or
                | Self::Xor
                | Self::MulHi
                | Self::UMulHi
                | Self::SetEq
                | Self::SetNe
        )
    }

    /// Whether the Z/2^64 ring normalizer expands inside this op rather than
    /// treating it as an opaque atom.
    #[inline]
    pub const fn is_ring_op(self) -> bool {
        matches!(
            self,
            Self::Const | Self::Add | Self::Sub | Self::Mul | Self::Shl | Self::Not
        )
    }
}

/// Compact 4-byte handle to a node inside an [`ExprArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct BvExprId(u32);

impl BvExprId {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn from_u32(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl Idx for BvExprId {
    #[inline]
    fn from_usize(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("ExprArena exceeded u32::MAX nodes"))
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact 16-byte arena node representing a 64-bit symbolic bit-vector DAG node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExprNode {
    Const(u64),
    Var(u32),
    Unary { op: Op, a: BvExprId },
    Binary { op: Op, a: BvExprId, b: BvExprId },
    Shift { op: Op, a: BvExprId, imm: u64 },
    SelectNZ { c: BvExprId, t: BvExprId, f: BvExprId },
}

const _: () = assert!(std::mem::size_of::<ExprNode>() == 16);

impl ExprNode {
    #[inline]
    pub const fn op(self) -> Op {
        match self {
            Self::Const(_) => Op::Const,
            Self::Var(_) => Op::Var,
            Self::Unary { op, .. } | Self::Binary { op, .. } | Self::Shift { op, .. } => op,
            Self::SelectNZ { .. } => Op::SelectNZ,
        }
    }

    #[inline]
    pub const fn imm(self) -> u64 {
        match self {
            Self::Const(v) | Self::Shift { imm: v, .. } => v,
            _ => 0,
        }
    }

    #[inline]
    pub const fn var_id(self) -> Option<u32> {
        match self {
            Self::Var(id) => Some(id),
            _ => None,
        }
    }

    #[inline]
    pub const fn kids(self) -> [Option<BvExprId>; 3] {
        match self {
            Self::Const(_) | Self::Var(_) => [None, None, None],
            Self::Unary { a, .. } | Self::Shift { a, .. } => [Some(a), None, None],
            Self::Binary { a, b, .. } => [Some(a), Some(b), None],
            Self::SelectNZ { c, t, f } => [Some(c), Some(t), Some(f)],
        }
    }
}

/// Errors returned by binary expression decoding.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DecodeError {
    #[error("bv: truncated expression")]
    Truncated,
    #[error("bv: expression too deep")]
    TooDeep,
    #[error("bv: unknown op {0}")]
    UnknownOp(u8),
    #[error("bv: truncated or overflowing varint")]
    BadVarint,
    #[error("bv: bad reference")]
    BadReference,
    #[error("bv: variable out of range ({0})")]
    VarOutOfRange(u64),
    #[error("bv: trailing bytes")]
    TrailingBytes,
}

/// Arena storing compact 16-byte [`ExprNode`]s addressed by [`BvExprId`].
#[derive(Clone, Debug, Default)]
pub struct ExprArena {
    nodes: IndexVec<BvExprId, ExprNode>,
}

impl ExprArena {
    #[inline]
    pub fn new() -> Self {
        Self {
            nodes: IndexVec::new(),
        }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: IndexVec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn node(&self, id: BvExprId) -> ExprNode {
        self.nodes[id]
    }

    #[inline]
    pub fn push(&mut self, node: ExprNode) -> BvExprId {
        self.nodes.push(node)
    }

    #[inline]
    pub fn const_val(&mut self, v: u64) -> BvExprId {
        self.nodes.push(ExprNode::Const(v))
    }

    #[inline]
    pub fn var(&mut self, id: u32) -> BvExprId {
        self.nodes.push(ExprNode::Var(id))
    }

    #[inline]
    pub fn add(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary { op: Op::Add, a, b })
    }

    #[inline]
    pub fn sub(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary { op: Op::Sub, a, b })
    }

    #[inline]
    pub fn mul(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary { op: Op::Mul, a, b })
    }

    #[inline]
    pub fn and(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary { op: Op::And, a, b })
    }

    #[inline]
    pub fn or(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary { op: Op::Or, a, b })
    }

    #[inline]
    pub fn xor(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary { op: Op::Xor, a, b })
    }

    #[inline]
    pub fn andn(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::Andn,
            a,
            b,
        })
    }

    #[inline]
    pub fn bin(&mut self, op: &str, a: BvExprId, b: BvExprId) -> Option<BvExprId> {
        let op = match op {
            "add" => Op::Add,
            "sub" => Op::Sub,
            "mul" => Op::Mul,
            "and" => Op::And,
            "or" => Op::Or,
            "xor" => Op::Xor,
            "andn" => Op::Andn,
            _ => return None,
        };
        Some(self.nodes.push(ExprNode::Binary { op, a, b }))
    }

    #[inline]
    pub fn not(&mut self, a: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Unary { op: Op::Not, a })
    }

    #[inline]
    pub fn ctz(&mut self, a: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Unary { op: Op::Ctz, a })
    }

    #[inline]
    pub fn clz(&mut self, a: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Unary { op: Op::Clz, a })
    }

    #[inline]
    pub fn popcnt(&mut self, a: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Unary { op: Op::Popcnt, a })
    }

    #[inline]
    pub fn set_eq(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::SetEq,
            a,
            b,
        })
    }

    #[inline]
    pub fn set_ne(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::SetNe,
            a,
            b,
        })
    }

    #[inline]
    pub fn set_lt(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::SetLt,
            a,
            b,
        })
    }

    #[inline]
    pub fn set_le(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::SetLe,
            a,
            b,
        })
    }

    #[inline]
    pub fn set_gt(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::SetGt,
            a,
            b,
        })
    }

    #[inline]
    pub fn set_ge(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::SetGe,
            a,
            b,
        })
    }

    #[inline]
    pub fn set(&mut self, name: &str, a: BvExprId, b: BvExprId) -> Option<BvExprId> {
        let op = match name {
            "eq" => Op::SetEq,
            "ne" => Op::SetNe,
            "lt" => Op::SetLt,
            "le" => Op::SetLe,
            "gt" => Op::SetGt,
            "ge" => Op::SetGe,
            _ => return None,
        };
        Some(self.nodes.push(ExprNode::Binary { op, a, b }))
    }

    #[inline]
    pub fn select(&mut self, c: BvExprId, t: BvExprId, f: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::SelectNZ { c, t, f })
    }

    #[inline]
    pub fn mul_hi(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::MulHi,
            a,
            b,
        })
    }

    /// High 64 bits of the unsigned 128-bit product of `a` and `b`.
    #[inline]
    pub fn umul_hi(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::UMulHi,
            a,
            b,
        })
    }

    #[inline]
    pub fn shl(&mut self, a: BvExprId, n: u64) -> BvExprId {
        self.nodes.push(ExprNode::Shift {
            op: Op::Shl,
            a,
            imm: n,
        })
    }

    #[inline]
    pub fn sar(&mut self, a: BvExprId, n: u64) -> BvExprId {
        self.nodes.push(ExprNode::Shift {
            op: Op::Sar,
            a,
            imm: n,
        })
    }

    #[inline]
    pub fn lshr(&mut self, a: BvExprId, n: u64) -> BvExprId {
        self.nodes.push(ExprNode::Shift {
            op: Op::Lshr,
            a,
            imm: n,
        })
    }

    #[inline]
    pub fn shl_var(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::ShlVar,
            a,
            b,
        })
    }

    #[inline]
    pub fn sar_var(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::SarVar,
            a,
            b,
        })
    }

    #[inline]
    pub fn lshr_var(&mut self, a: BvExprId, b: BvExprId) -> BvExprId {
        self.nodes.push(ExprNode::Binary {
            op: Op::LshrVar,
            a,
            b,
        })
    }

    #[inline]
    pub fn shift(&mut self, op: &str, a: BvExprId, n: u64) -> Option<BvExprId> {
        let op = match op {
            "shl" => Op::Shl,
            "sar" => Op::Sar,
            "lshr" => Op::Lshr,
            _ => return None,
        };
        Some(self.nodes.push(ExprNode::Shift { op, a, imm: n }))
    }

    /// Evaluates `id` under concrete variable values `inputs` (missing variables evaluate to 0).
    /// Memoized per node so shared DAGs evaluate in linear time.
    pub fn eval(&self, id: BvExprId, inputs: &[u64]) -> u64 {
        let mut memo = vec![None; self.nodes.len()];
        self.eval_memo(id, inputs, &mut memo)
    }

    pub(crate) fn eval_memo(&self, id: BvExprId, inputs: &[u64], memo: &mut [Option<u64>]) -> u64 {
        if let Some(v) = memo[id.index()] {
            return v;
        }
        let v = match self.nodes[id] {
            ExprNode::Const(imm) => imm,
            ExprNode::Var(vid) => inputs.get(vid as usize).copied().unwrap_or(0),
            ExprNode::Unary { op, a } => {
                let va = self.eval_memo(a, inputs, memo);
                match op {
                    Op::Not => !va,
                    Op::Ctz => va.trailing_zeros() as u64,
                    Op::Clz => va.leading_zeros() as u64,
                    Op::Popcnt => va.count_ones() as u64,
                    _ => unreachable!(),
                }
            }
            ExprNode::Shift { op, a, imm } => {
                let va = self.eval_memo(a, inputs, memo);
                let amt = (imm & 63) as u32;
                match op {
                    Op::Shl => va.wrapping_shl(amt),
                    Op::Sar => (va as i64).wrapping_shr(amt) as u64,
                    Op::Lshr => va.wrapping_shr(amt),
                    _ => unreachable!(),
                }
            }
            ExprNode::Binary { op, a, b } => {
                let va = self.eval_memo(a, inputs, memo);
                let vb = self.eval_memo(b, inputs, memo);
                match op {
                    Op::Add => va.wrapping_add(vb),
                    Op::Sub => va.wrapping_sub(vb),
                    Op::Mul => va.wrapping_mul(vb),
                    Op::And => va & vb,
                    Op::Or => va | vb,
                    Op::Xor => va ^ vb,
                    Op::Andn => va & !vb,
                    Op::SetEq => u64::from(va == vb),
                    Op::SetNe => u64::from(va != vb),
                    Op::SetLt => u64::from((va as i64) < (vb as i64)),
                    Op::SetLe => u64::from((va as i64) <= (vb as i64)),
                    Op::SetGt => u64::from((va as i64) > (vb as i64)),
                    Op::SetGe => u64::from((va as i64) >= (vb as i64)),
                    Op::MulHi => mul_hi_signed(va, vb),
                    Op::UMulHi => mul_hi_unsigned(va, vb),
                    Op::ShlVar => va.wrapping_shl((vb & 63) as u32),
                    Op::SarVar => (va as i64).wrapping_shr((vb & 63) as u32) as u64,
                    Op::LshrVar => va.wrapping_shr((vb & 63) as u32),
                    _ => unreachable!(),
                }
            }
            ExprNode::SelectNZ { c, t, f } => {
                let vc = self.eval_memo(c, inputs, memo);
                if vc != 0 {
                    self.eval_memo(t, inputs, memo)
                } else {
                    self.eval_memo(f, inputs, memo)
                }
            }
        };
        memo[id.index()] = Some(v);
        v
    }

    /// Returns the maximum variable ID reachable from `roots`, or `None` if no variables appear.
    pub fn max_variable(&self, roots: &[BvExprId]) -> Option<u32> {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack: Vec<BvExprId> = roots.to_vec();
        let mut max_id: Option<u32> = None;
        while let Some(id) = stack.pop() {
            let idx = id.index();
            if seen[idx] {
                continue;
            }
            seen[idx] = true;
            match self.nodes[id] {
                ExprNode::Var(v) => {
                    max_id = Some(max_id.map_or(v, |m| m.max(v)));
                }
                ExprNode::Const(_) => {}
                ExprNode::Unary { a, .. } | ExprNode::Shift { a, .. } => stack.push(a),
                ExprNode::Binary { a, b, .. } => {
                    stack.push(b);
                    stack.push(a);
                }
                ExprNode::SelectNZ { c, t, f } => {
                    stack.push(f);
                    stack.push(t);
                    stack.push(c);
                }
            }
        }
        max_id
    }

    /// Encodes `id` in prefix order using unsigned LEB128 varints and `OP_REF` (19)
    /// back-references for shared DAG nodes.
    pub fn encode(&self, id: BvExprId) -> Vec<u8> {
        let mut out = Vec::new();
        let mut index = vec![u64::MAX; self.nodes.len()];
        let mut next_idx: u64 = 0;
        self.encode_rec(id, &mut index, &mut next_idx, &mut out);
        out
    }

    fn encode_rec(
        &self,
        id: BvExprId,
        index: &mut [u64],
        next_idx: &mut u64,
        out: &mut Vec<u8>,
    ) {
        let existing = index[id.index()];
        if existing != u64::MAX {
            out.push(OP_REF);
            encode_uvarint(existing, out);
            return;
        }
        index[id.index()] = *next_idx;
        *next_idx += 1;
        let node = self.nodes[id];
        out.push(node.op() as u8);
        match node {
            ExprNode::Const(imm) => encode_uvarint(imm, out),
            ExprNode::Var(vid) => encode_uvarint(vid as u64, out),
            ExprNode::Shift { a, imm, .. } => {
                encode_uvarint(imm, out);
                self.encode_rec(a, index, next_idx, out);
            }
            ExprNode::Unary { a, .. } => {
                self.encode_rec(a, index, next_idx, out);
            }
            ExprNode::Binary { a, b, .. } => {
                self.encode_rec(a, index, next_idx, out);
                self.encode_rec(b, index, next_idx, out);
            }
            ExprNode::SelectNZ { c, t, f } => {
                self.encode_rec(c, index, next_idx, out);
                self.encode_rec(t, index, next_idx, out);
                self.encode_rec(f, index, next_idx, out);
            }
        }
    }

    /// Decodes a binary-encoded expression into this arena.
    pub fn decode(&mut self, bytes: &[u8]) -> Result<BvExprId, DecodeError> {
        let mut table: Vec<(BvExprId, bool)> = Vec::new();
        let (id, rest) = self.decode_rec(bytes, 0, &mut table)?;
        if !rest.is_empty() {
            return Err(DecodeError::TrailingBytes);
        }
        Ok(id)
    }

    fn decode_rec<'a>(
        &mut self,
        b: &'a [u8],
        depth: usize,
        table: &mut Vec<(BvExprId, bool)>,
    ) -> Result<(BvExprId, &'a [u8]), DecodeError> {
        if b.is_empty() {
            return Err(DecodeError::Truncated);
        }
        if depth > MAX_DECODE_DEPTH {
            return Err(DecodeError::TooDeep);
        }
        let op_byte = b[0];
        if op_byte >= OP_COUNT {
            return Err(DecodeError::UnknownOp(op_byte));
        }
        let mut b = &b[1..];
        if op_byte == OP_REF {
            let (v, n) = decode_uvarint(b)?;
            let idx = usize::try_from(v).map_err(|_| DecodeError::BadReference)?;
            let &(ref_id, completed) = table.get(idx).ok_or(DecodeError::BadReference)?;
            if !completed {
                return Err(DecodeError::BadReference);
            }
            return Ok((ref_id, &b[n..]));
        }
        let op = Op::from_byte(op_byte).ok_or(DecodeError::UnknownOp(op_byte))?;
        let slot_idx = table.len();
        let placeholder_id = self.nodes.push(ExprNode::Const(0));
        table.push((placeholder_id, false));

        let node = match op {
            Op::Const => {
                let (v, n) = decode_uvarint(b)?;
                b = &b[n..];
                ExprNode::Const(v)
            }
            Op::Var => {
                let (v, n) = decode_uvarint(b)?;
                b = &b[n..];
                if v > MAX_DECODE_VAR_ID {
                    return Err(DecodeError::VarOutOfRange(v));
                }
                ExprNode::Var(v as u32)
            }
            Op::Shl | Op::Sar | Op::Lshr => {
                let (v, n) = decode_uvarint(b)?;
                b = &b[n..];
                let (a, rest) = self.decode_rec(b, depth + 1, table)?;
                b = rest;
                ExprNode::Shift { op, a, imm: v }
            }
            Op::Not | Op::Ctz | Op::Clz | Op::Popcnt => {
                let (a, rest) = self.decode_rec(b, depth + 1, table)?;
                b = rest;
                ExprNode::Unary { op, a }
            }
            Op::SelectNZ => {
                let (c, rest) = self.decode_rec(b, depth + 1, table)?;
                let (t, rest) = self.decode_rec(rest, depth + 1, table)?;
                let (f, rest) = self.decode_rec(rest, depth + 1, table)?;
                b = rest;
                ExprNode::SelectNZ { c, t, f }
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::And
            | Op::Or
            | Op::Xor
            | Op::Andn
            | Op::SetEq
            | Op::SetNe
            | Op::SetLt
            | Op::SetLe
            | Op::SetGt
            | Op::SetGe
            | Op::MulHi
            | Op::UMulHi
            | Op::ShlVar
            | Op::SarVar
            | Op::LshrVar => {
                let (ka, rest) = self.decode_rec(b, depth + 1, table)?;
                let (kb, rest) = self.decode_rec(rest, depth + 1, table)?;
                b = rest;
                ExprNode::Binary { op, a: ka, b: kb }
            }
        };

        self.nodes[placeholder_id] = node;
        table[slot_idx].1 = true;
        Ok((placeholder_id, b))
    }

    /// Renumbers variables of `a` and `b` densely (`0, 1, ...`) in first-appearance
    /// prefix order in `a` then `b`, preserving DAG sharing.
    pub fn canonical(&mut self, a: BvExprId, b: BvExprId) -> (BvExprId, BvExprId, usize) {
        let mut names: DetHashMap<u32, u32> = det_map();
        let mut done: Vec<Option<BvExprId>> = vec![None; self.nodes.len()];
        let ca = self.canonical_rec(a, &mut names, &mut done);
        let cb = self.canonical_rec(b, &mut names, &mut done);
        (ca, cb, names.len())
    }

    fn canonical_rec(
        &mut self,
        id: BvExprId,
        names: &mut DetHashMap<u32, u32>,
        done: &mut [Option<BvExprId>],
    ) -> BvExprId {
        if let Some(r) = done[id.index()] {
            return r;
        }
        let node = self.nodes[id];
        let new_node = match node {
            ExprNode::Const(imm) => ExprNode::Const(imm),
            ExprNode::Var(vid) => {
                let next = names.len() as u32;
                let mapped = *names.entry(vid).or_insert(next);
                ExprNode::Var(mapped)
            }
            ExprNode::Unary { op, a } => {
                let ra = self.canonical_rec(a, names, done);
                ExprNode::Unary { op, a: ra }
            }
            ExprNode::Shift { op, a, imm } => {
                let ra = self.canonical_rec(a, names, done);
                ExprNode::Shift { op, a: ra, imm }
            }
            ExprNode::Binary { op, a, b } => {
                let ra = self.canonical_rec(a, names, done);
                let rb = self.canonical_rec(b, names, done);
                ExprNode::Binary { op, a: ra, b: rb }
            }
            ExprNode::SelectNZ { c, t, f } => {
                let rc = self.canonical_rec(c, names, done);
                let rt = self.canonical_rec(t, names, done);
                let rf = self.canonical_rec(f, names, done);
                ExprNode::SelectNZ {
                    c: rc,
                    t: rt,
                    f: rf,
                }
            }
        };
        let r = self.nodes.push(new_node);
        done[id.index()] = Some(r);
        r
    }

    /// Structural equality of two expressions (ignoring pointer/ID identity).
    pub fn same_structure(&self, a: BvExprId, b: BvExprId) -> bool {
        let mut equal: DetHashMap<(BvExprId, BvExprId), bool> = det_map();
        self.same_structure_rec(a, b, &mut equal)
    }

    fn same_structure_rec(
        &self,
        a: BvExprId,
        b: BvExprId,
        equal: &mut DetHashMap<(BvExprId, BvExprId), bool>,
    ) -> bool {
        if a == b {
            return true;
        }
        let na = self.nodes[a];
        let nb = self.nodes[b];
        if na.op() != nb.op() || na.imm() != nb.imm() || na.var_id() != nb.var_id() {
            return false;
        }
        if equal.get(&(a, b)).copied() == Some(true) {
            return true;
        }
        let res = match (na, nb) {
            (ExprNode::Const(_), ExprNode::Const(_)) | (ExprNode::Var(_), ExprNode::Var(_)) => true,
            (ExprNode::Unary { a: a1, .. }, ExprNode::Unary { a: b1, .. })
            | (ExprNode::Shift { a: a1, .. }, ExprNode::Shift { a: b1, .. }) => {
                self.same_structure_rec(a1, b1, equal)
            }
            (ExprNode::Binary { a: a1, b: a2, .. }, ExprNode::Binary { a: b1, b: b2, .. }) => {
                self.same_structure_rec(a1, b1, equal) && self.same_structure_rec(a2, b2, equal)
            }
            (
                ExprNode::SelectNZ {
                    c: a1,
                    t: a2,
                    f: a3,
                },
                ExprNode::SelectNZ {
                    c: b1,
                    t: b2,
                    f: b3,
                },
            ) => {
                self.same_structure_rec(a1, b1, equal)
                    && self.same_structure_rec(a2, b2, equal)
                    && self.same_structure_rec(a3, b3, equal)
            }
            _ => false,
        };
        if res {
            equal.insert((a, b), true);
        }
        res
    }

    /// Reports whether `a` and `b` are structurally equal up to swapping operands
    /// of commutative operations (`+`, `*`, `&`, `|`, `^`, `mulhi`, `eq`, `ne`).
    pub fn same_up_to_commutation(&self, a: BvExprId, b: BvExprId) -> bool {
        let mut memo: DetHashMap<(BvExprId, BvExprId), bool> = det_map();
        self.same_comm_rec(a, b, &mut memo)
    }

    fn same_comm_rec(
        &self,
        a: BvExprId,
        b: BvExprId,
        memo: &mut DetHashMap<(BvExprId, BvExprId), bool>,
    ) -> bool {
        if a == b {
            return true;
        }
        let na = self.nodes[a];
        let nb = self.nodes[b];
        if na.op() != nb.op() || na.imm() != nb.imm() || na.var_id() != nb.var_id() {
            return false;
        }
        if let Some(&r) = memo.get(&(a, b)) {
            return r;
        }
        memo.insert((a, b), false);
        let r = match (na, nb) {
            (ExprNode::Const(_), ExprNode::Const(_)) | (ExprNode::Var(_), ExprNode::Var(_)) => true,
            (ExprNode::Unary { a: a1, .. }, ExprNode::Unary { a: b1, .. })
            | (ExprNode::Shift { a: a1, .. }, ExprNode::Shift { a: b1, .. }) => {
                self.same_comm_rec(a1, b1, memo)
            }
            (ExprNode::Binary { op, a: a1, b: a2 }, ExprNode::Binary { a: b1, b: b2, .. }) => {
                (self.same_comm_rec(a1, b1, memo) && self.same_comm_rec(a2, b2, memo))
                    || (op.is_commutative()
                        && self.same_comm_rec(a1, b2, memo)
                        && self.same_comm_rec(a2, b1, memo))
            }
            (
                ExprNode::SelectNZ {
                    c: a1,
                    t: a2,
                    f: a3,
                },
                ExprNode::SelectNZ {
                    c: b1,
                    t: b2,
                    f: b3,
                },
            ) => {
                self.same_comm_rec(a1, b1, memo)
                    && self.same_comm_rec(a2, b2, memo)
                    && self.same_comm_rec(a3, b3, memo)
            }
            _ => false,
        };
        memo.insert((a, b), r);
        r
    }

    /// Computes dense bottom-up structural equivalence IDs for all nodes reachable from `roots`.
    /// Equal `(op, imm, var_id, child_structural_ids)` receive identical `u32` IDs.
    pub(crate) fn compute_structural_ids(&self, roots: &[BvExprId]) -> Vec<u32> {
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct Shape {
            op: Op,
            imm: u64,
            var_id: u32,
            a: u32,
            b: u32,
            c: u32,
        }
        let mut ids = vec![u32::MAX; self.nodes.len()];
        let mut shapes: DetHashMap<Shape, u32> = det_map();

        fn intern(
            arena: &ExprArena,
            id: BvExprId,
            ids: &mut [u32],
            shapes: &mut DetHashMap<Shape, u32>,
        ) -> u32 {
            let existing = ids[id.index()];
            if existing != u32::MAX {
                return existing;
            }
            let node = arena.nodes[id];
            let shape = match node {
                ExprNode::Const(imm) => Shape {
                    op: Op::Const,
                    imm,
                    var_id: 0,
                    a: u32::MAX,
                    b: u32::MAX,
                    c: u32::MAX,
                },
                ExprNode::Var(var_id) => Shape {
                    op: Op::Var,
                    imm: 0,
                    var_id,
                    a: u32::MAX,
                    b: u32::MAX,
                    c: u32::MAX,
                },
                ExprNode::Unary { op, a } => Shape {
                    op,
                    imm: 0,
                    var_id: 0,
                    a: intern(arena, a, ids, shapes),
                    b: u32::MAX,
                    c: u32::MAX,
                },
                ExprNode::Shift { op, a, imm } => Shape {
                    op,
                    imm,
                    var_id: 0,
                    a: intern(arena, a, ids, shapes),
                    b: u32::MAX,
                    c: u32::MAX,
                },
                ExprNode::Binary { op, a, b } => Shape {
                    op,
                    imm: 0,
                    var_id: 0,
                    a: intern(arena, a, ids, shapes),
                    b: intern(arena, b, ids, shapes),
                    c: u32::MAX,
                },
                ExprNode::SelectNZ { c, t, f } => Shape {
                    op: Op::SelectNZ,
                    imm: 0,
                    var_id: 0,
                    a: intern(arena, c, ids, shapes),
                    b: intern(arena, t, ids, shapes),
                    c: intern(arena, f, ids, shapes),
                },
            };
            let next = shapes.len() as u32;
            let sid = *shapes.entry(shape).or_insert(next);
            ids[id.index()] = sid;
            sid
        }

        for &root in roots {
            intern(self, root, &mut ids, &mut shapes);
        }
        ids
    }

    /// Imports an owned/Arc [`Expr`] DAG into this arena, preserving pointer sharing.
    pub fn import_expr(&mut self, expr: &Expr) -> BvExprId {
        let mut seen = det_map();
        self.import_expr_with_map(expr, &mut seen)
    }

    /// Imports an [`Expr`] using a caller-supplied pointer map so multiple roots
    /// share common sub-DAGs in the arena.
    pub fn import_expr_with_map(
        &mut self,
        expr: &Expr,
        seen: &mut DetHashMap<usize, BvExprId>,
    ) -> BvExprId {
        let ptr = expr.ptr_id();
        if let Some(&id) = seen.get(&ptr) {
            return id;
        }
        let node = match expr.0.as_ref() {
            ExprRepr::Const(v) => ExprNode::Const(*v),
            ExprRepr::Var(id) => ExprNode::Var(*id),
            ExprRepr::Unary { op, a } => {
                let ra = self.import_expr_with_map(a, seen);
                ExprNode::Unary { op: *op, a: ra }
            }
            ExprRepr::Shift { op, a, imm } => {
                let ra = self.import_expr_with_map(a, seen);
                ExprNode::Shift {
                    op: *op,
                    a: ra,
                    imm: *imm,
                }
            }
            ExprRepr::Binary { op, a, b } => {
                let ra = self.import_expr_with_map(a, seen);
                let rb = self.import_expr_with_map(b, seen);
                ExprNode::Binary {
                    op: *op,
                    a: ra,
                    b: rb,
                }
            }
            ExprRepr::SelectNZ { c, t, f } => {
                let rc = self.import_expr_with_map(c, seen);
                let rt = self.import_expr_with_map(t, seen);
                let rf = self.import_expr_with_map(f, seen);
                ExprNode::SelectNZ {
                    c: rc,
                    t: rt,
                    f: rf,
                }
            }
        };
        let id = self.nodes.push(node);
        seen.insert(ptr, id);
        id
    }

    /// Imports an [`Expr`] while also recording the original `&Expr` clone for each
    /// created `BvExprId` (used by `ring_key` to preserve caller pointer identity).
    pub(crate) fn import_expr_tracked(&mut self, expr: &Expr) -> (BvExprId, Vec<Expr>) {
        let mut seen = det_map();
        let mut back = Vec::new();
        let id = self.import_expr_tracked_rec(expr, &mut seen, &mut back);
        (id, back)
    }

    fn import_expr_tracked_rec(
        &mut self,
        expr: &Expr,
        seen: &mut DetHashMap<usize, BvExprId>,
        back: &mut Vec<Expr>,
    ) -> BvExprId {
        let ptr = expr.ptr_id();
        if let Some(&id) = seen.get(&ptr) {
            return id;
        }
        let node = match expr.0.as_ref() {
            ExprRepr::Const(v) => ExprNode::Const(*v),
            ExprRepr::Var(id) => ExprNode::Var(*id),
            ExprRepr::Unary { op, a } => {
                let ra = self.import_expr_tracked_rec(a, seen, back);
                ExprNode::Unary { op: *op, a: ra }
            }
            ExprRepr::Shift { op, a, imm } => {
                let ra = self.import_expr_tracked_rec(a, seen, back);
                ExprNode::Shift {
                    op: *op,
                    a: ra,
                    imm: *imm,
                }
            }
            ExprRepr::Binary { op, a, b } => {
                let ra = self.import_expr_tracked_rec(a, seen, back);
                let rb = self.import_expr_tracked_rec(b, seen, back);
                ExprNode::Binary {
                    op: *op,
                    a: ra,
                    b: rb,
                }
            }
            ExprRepr::SelectNZ { c, t, f } => {
                let rc = self.import_expr_tracked_rec(c, seen, back);
                let rt = self.import_expr_tracked_rec(t, seen, back);
                let rf = self.import_expr_tracked_rec(f, seen, back);
                ExprNode::SelectNZ {
                    c: rc,
                    t: rt,
                    f: rf,
                }
            }
        };
        let id = self.nodes.push(node);
        debug_assert_eq!(back.len(), id.index());
        back.push(expr.clone());
        seen.insert(ptr, id);
        id
    }

    /// Exports an arena node as an owned `Arc`-backed [`Expr`], preserving DAG sharing.
    pub fn export_expr(&self, id: BvExprId) -> Expr {
        let mut cache: Vec<Option<Expr>> = vec![None; self.nodes.len()];
        self.export_expr_rec(id, &mut cache)
    }

    fn export_expr_rec(&self, id: BvExprId, cache: &mut [Option<Expr>]) -> Expr {
        if let Some(ref e) = cache[id.index()] {
            return e.clone();
        }
        let repr = match self.nodes[id] {
            ExprNode::Const(v) => ExprRepr::Const(v),
            ExprNode::Var(vid) => ExprRepr::Var(vid),
            ExprNode::Unary { op, a } => ExprRepr::Unary {
                op,
                a: self.export_expr_rec(a, cache),
            },
            ExprNode::Shift { op, a, imm } => ExprRepr::Shift {
                op,
                a: self.export_expr_rec(a, cache),
                imm,
            },
            ExprNode::Binary { op, a, b } => ExprRepr::Binary {
                op,
                a: self.export_expr_rec(a, cache),
                b: self.export_expr_rec(b, cache),
            },
            ExprNode::SelectNZ { c, t, f } => ExprRepr::SelectNZ {
                c: self.export_expr_rec(c, cache),
                t: self.export_expr_rec(t, cache),
                f: self.export_expr_rec(f, cache),
            },
        };
        let expr = Expr(Arc::new(repr));
        cache[id.index()] = Some(expr.clone());
        expr
    }
}

/// Internal representation of an `Arc`-backed [`Expr`].
#[derive(Debug)]
enum ExprRepr {
    Const(u64),
    Var(u32),
    Unary { op: Op, a: Expr },
    Binary { op: Op, a: Expr, b: Expr },
    Shift { op: Op, a: Expr, imm: u64 },
    SelectNZ { c: Expr, t: Expr, f: Expr },
}

/// Ergonomic `Arc`-backed 64-bit symbolic bit-vector DAG expression.
///
/// Cloning is O(1) and preserves DAG sharing. Dropping deep chains is iterative
/// so arbitrarily deep expressions will not overflow the stack.
#[derive(Clone)]
pub struct Expr(Arc<ExprRepr>);

impl Drop for Expr {
    fn drop(&mut self) {
        if Arc::strong_count(&self.0) != 1 {
            return;
        }
        // Only engage the iterative worklist when dropping the sole owner of a
        // non-leaf node, preventing recursive stack overflow on deep chains.
        let mut stack: Vec<Arc<ExprRepr>> = Vec::new();
        if let Some(repr) = Arc::get_mut(&mut self.0) {
            drain_children(repr, &mut stack);
        }
        while let Some(mut node) = stack.pop() {
            if let Some(repr) = Arc::get_mut(&mut node) {
                drain_children(repr, &mut stack);
            }
        }
    }
}

#[inline]
fn drain_children(repr: &mut ExprRepr, stack: &mut Vec<Arc<ExprRepr>>) {
    let dummy = || Expr(Arc::new(ExprRepr::Const(0)));
    match repr {
        ExprRepr::Const(_) | ExprRepr::Var(_) => {}
        ExprRepr::Unary { a, .. } | ExprRepr::Shift { a, .. } => {
            if Arc::strong_count(&a.0) == 1 {
                let child = std::mem::replace(a, dummy());
                stack.push(Arc::clone(&child.0));
                std::mem::forget(child);
            }
        }
        ExprRepr::Binary { a, b, .. } => {
            if Arc::strong_count(&a.0) == 1 {
                let child = std::mem::replace(a, dummy());
                stack.push(Arc::clone(&child.0));
                std::mem::forget(child);
            }
            if Arc::strong_count(&b.0) == 1 {
                let child = std::mem::replace(b, dummy());
                stack.push(Arc::clone(&child.0));
                std::mem::forget(child);
            }
        }
        ExprRepr::SelectNZ { c, t, f } => {
            for child_ref in [c, t, f] {
                if Arc::strong_count(&child_ref.0) == 1 {
                    let child = std::mem::replace(child_ref, dummy());
                    stack.push(Arc::clone(&child.0));
                    std::mem::forget(child);
                }
            }
        }
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.as_ref() {
            ExprRepr::Const(v) => write!(f, "Const({v:#x})"),
            ExprRepr::Var(id) => write!(f, "Var({id})"),
            ExprRepr::Unary { op, a } => write!(f, "{op:?}({a:?})"),
            ExprRepr::Shift { op, a, imm } => write!(f, "{op:?}({a:?}, {imm})"),
            ExprRepr::Binary { op, a, b } => write!(f, "{op:?}({a:?}, {b:?})"),
            ExprRepr::SelectNZ { c, t, f: fls } => write!(f, "SelectNZ({c:?}, {t:?}, {fls:?})"),
        }
    }
}

impl Expr {
    /// Returns a unique pointer-identity tag for this `Arc` node.
    #[inline]
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    /// Returns the opcode of this node.
    #[inline]
    pub fn op(&self) -> Op {
        match self.0.as_ref() {
            ExprRepr::Const(_) => Op::Const,
            ExprRepr::Var(_) => Op::Var,
            ExprRepr::Unary { op, .. }
            | ExprRepr::Binary { op, .. }
            | ExprRepr::Shift { op, .. } => *op,
            ExprRepr::SelectNZ { .. } => Op::SelectNZ,
        }
    }

    /// Returns the immediate value for `Const`, `Shl`, or `Sar` (0 otherwise).
    #[inline]
    pub fn imm(&self) -> u64 {
        match self.0.as_ref() {
            ExprRepr::Const(v) | ExprRepr::Shift { imm: v, .. } => *v,
            _ => 0,
        }
    }

    /// Returns the variable ID if this node is a `Var`.
    #[inline]
    pub fn var_id(&self) -> Option<u32> {
        match self.0.as_ref() {
            ExprRepr::Var(id) => Some(*id),
            _ => None,
        }
    }

    #[inline]
    pub fn const_val(v: u64) -> Self {
        Self(Arc::new(ExprRepr::Const(v)))
    }

    #[inline]
    pub fn var(id: u32) -> Self {
        Self(Arc::new(ExprRepr::Var(id)))
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn add(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary { op: Op::Add, a, b }))
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn sub(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary { op: Op::Sub, a, b }))
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn mul(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary { op: Op::Mul, a, b }))
    }

    #[inline]
    pub fn and(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary { op: Op::And, a, b }))
    }

    #[inline]
    pub fn or(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary { op: Op::Or, a, b }))
    }

    #[inline]
    pub fn xor(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary { op: Op::Xor, a, b }))
    }

    #[inline]
    pub fn andn(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::Andn,
            a,
            b,
        }))
    }

    /// Constructs a binary expression by MIR name (`"add"`, `"sub"`, `"mul"`, `"and"`, `"or"`, `"xor"`, `"andn"`).
    #[inline]
    pub fn bin(op: &str, a: Self, b: Self) -> Option<Self> {
        let op = match op {
            "add" => Op::Add,
            "sub" => Op::Sub,
            "mul" => Op::Mul,
            "and" => Op::And,
            "or" => Op::Or,
            "xor" => Op::Xor,
            "andn" => Op::Andn,
            _ => return None,
        };
        Some(Self(Arc::new(ExprRepr::Binary { op, a, b })))
    }

    /// Bitwise complement of `a`.
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn not(a: Self) -> Self {
        Self(Arc::new(ExprRepr::Unary { op: Op::Not, a }))
    }

    /// Count trailing zeros of `a` (64 for zero).
    #[inline]
    pub fn ctz(a: Self) -> Self {
        Self(Arc::new(ExprRepr::Unary { op: Op::Ctz, a }))
    }

    /// Count leading zeros of `a` (64 for zero).
    #[inline]
    pub fn clz(a: Self) -> Self {
        Self(Arc::new(ExprRepr::Unary { op: Op::Clz, a }))
    }

    /// Population count (number of set bits) of `a` (`0..=64`).
    #[inline]
    pub fn popcnt(a: Self) -> Self {
        Self(Arc::new(ExprRepr::Unary { op: Op::Popcnt, a }))
    }

    /// Signed comparison (`"eq"`, `"ne"`, `"lt"`, `"le"`, `"gt"`, `"ge"`): 1 when true, 0 otherwise.
    #[inline]
    pub fn set(name: &str, a: Self, b: Self) -> Option<Self> {
        let op = match name {
            "eq" => Op::SetEq,
            "ne" => Op::SetNe,
            "lt" => Op::SetLt,
            "le" => Op::SetLe,
            "gt" => Op::SetGt,
            "ge" => Op::SetGe,
            _ => return None,
        };
        Some(Self(Arc::new(ExprRepr::Binary { op, a, b })))
    }

    #[inline]
    pub fn set_eq(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::SetEq,
            a,
            b,
        }))
    }

    #[inline]
    pub fn set_ne(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::SetNe,
            a,
            b,
        }))
    }

    #[inline]
    pub fn set_lt(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::SetLt,
            a,
            b,
        }))
    }

    #[inline]
    pub fn set_le(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::SetLe,
            a,
            b,
        }))
    }

    #[inline]
    pub fn set_gt(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::SetGt,
            a,
            b,
        }))
    }

    #[inline]
    pub fn set_ge(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::SetGe,
            a,
            b,
        }))
    }

    /// `t` when `c` is nonzero, `f` otherwise.
    #[inline]
    pub fn select(c: Self, t: Self, f: Self) -> Self {
        Self(Arc::new(ExprRepr::SelectNZ { c, t, f }))
    }

    /// High 64 bits of the signed 128-bit product of `a` and `b`.
    #[inline]
    pub fn mul_hi(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::MulHi,
            a,
            b,
        }))
    }

    /// High 64 bits of the unsigned 128-bit product of `a` and `b`.
    #[inline]
    pub fn umul_hi(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::UMulHi,
            a,
            b,
        }))
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn shl(a: Self, n: u64) -> Self {
        Self(Arc::new(ExprRepr::Shift {
            op: Op::Shl,
            a,
            imm: n,
        }))
    }

    #[inline]
    pub fn sar(a: Self, n: u64) -> Self {
        Self(Arc::new(ExprRepr::Shift {
            op: Op::Sar,
            a,
            imm: n,
        }))
    }

    #[inline]
    pub fn lshr(a: Self, n: u64) -> Self {
        Self(Arc::new(ExprRepr::Shift {
            op: Op::Lshr,
            a,
            imm: n,
        }))
    }

    /// Left shift `a << (b & 63)` by a symbolic shift amount `b`.
    #[inline]
    pub fn shl_var(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::ShlVar,
            a,
            b,
        }))
    }

    /// Arithmetic right shift `(a as i64) >> (b & 63)` by a symbolic shift amount `b`.
    #[inline]
    pub fn sar_var(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::SarVar,
            a,
            b,
        }))
    }

    /// Logical right shift `a >> (b & 63)` by a symbolic shift amount `b`.
    #[inline]
    pub fn lshr_var(a: Self, b: Self) -> Self {
        Self(Arc::new(ExprRepr::Binary {
            op: Op::LshrVar,
            a,
            b,
        }))
    }

    #[inline]
    pub fn shift(op: &str, a: Self, n: u64) -> Option<Self> {
        let op = match op {
            "shl" => Op::Shl,
            "sar" => Op::Sar,
            "lshr" => Op::Lshr,
            _ => return None,
        };
        Some(Self(Arc::new(ExprRepr::Shift { op, a, imm: n })))
    }

    /// Encodes this expression in prefix order using unsigned LEB128 varints
    /// and `OP_REF` (19) DAG back-references.
    pub fn encode(&self) -> Vec<u8> {
        let mut arena = ExprArena::new();
        let id = arena.import_expr(self);
        arena.encode(id)
    }

    /// Decodes a binary-encoded expression.
    pub fn decode(bytes: &[u8]) -> Result<Self, DecodeError> {
        let mut arena = ExprArena::new();
        let id = arena.decode(bytes)?;
        Ok(arena.export_expr(id))
    }

    /// Evaluates this expression under concrete inputs.
    pub fn eval(&self, inputs: &[u64]) -> u64 {
        let mut arena = ExprArena::new();
        let id = arena.import_expr(self);
        arena.eval(id, inputs)
    }
}

impl std::ops::Add for Expr {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}

impl std::ops::Sub for Expr {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}

impl std::ops::Mul for Expr {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::mul(self, rhs)
    }
}

impl std::ops::BitAnd for Expr {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self::and(self, rhs)
    }
}

impl std::ops::BitOr for Expr {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self::or(self, rhs)
    }
}

impl std::ops::BitXor for Expr {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self::xor(self, rhs)
    }
}

impl std::ops::Not for Expr {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self::not(self)
    }
}

impl std::ops::Shl<u64> for Expr {
    type Output = Self;
    #[inline]
    fn shl(self, rhs: u64) -> Self {
        Self::shl(self, rhs)
    }
}

/// Evaluates `e` under concrete `inputs` (missing variables evaluate to 0).
#[inline]
pub fn eval(e: &Expr, inputs: &[u64]) -> u64 {
    e.eval(inputs)
}

/// Serializes `e` using prefix-order LEB128 varints and DAG back-references.
#[inline]
pub fn encode(e: &Expr) -> Vec<u8> {
    e.encode()
}

/// Deserializes an expression encoded with [`encode`].
#[inline]
pub fn decode(bytes: &[u8]) -> Result<Expr, DecodeError> {
    Expr::decode(bytes)
}

/// Renumbers variables of `a` and `b` densely in first-appearance order in `a`
/// then `b`, preserving DAG sharing.
pub fn canonical(a: &Expr, b: &Expr) -> (Expr, Expr, usize) {
    let mut arena = ExprArena::new();
    let mut seen = det_map();
    let ia = arena.import_expr_with_map(a, &mut seen);
    let ib = arena.import_expr_with_map(b, &mut seen);
    let (ca, cb, n) = arena.canonical(ia, ib);
    let mut cache: Vec<Option<Expr>> = vec![None; arena.len()];
    let ea = arena.export_expr_rec(ca, &mut cache);
    let eb = arena.export_expr_rec(cb, &mut cache);
    (ea, eb, n)
}

/// Reports whether `a` and `b` are structurally equal up to swapping operands
/// of commutative operations.
pub fn same_up_to_commutation(a: &Expr, b: &Expr) -> bool {
    let mut arena = ExprArena::new();
    let mut seen = det_map();
    let ia = arena.import_expr_with_map(a, &mut seen);
    let ib = arena.import_expr_with_map(b, &mut seen);
    arena.same_up_to_commutation(ia, ib)
}

/// Appends an unsigned LEB128 varint (matching Go's `binary.AppendUvarint`).
#[inline]
pub(crate) fn encode_uvarint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decodes an unsigned LEB128 varint (matching Go's `binary.Uvarint`),
/// rejecting truncated or >64-bit overflowing encodings.
#[inline]
pub(crate) fn decode_uvarint(b: &[u8]) -> Result<(u64, usize), DecodeError> {
    let mut x: u64 = 0;
    let mut shift: u32 = 0;
    for (i, &byte) in b.iter().enumerate() {
        if i == 10 {
            return Err(DecodeError::BadVarint);
        }
        if byte < 0x80 {
            if i == 9 && byte > 1 {
                return Err(DecodeError::BadVarint);
            }
            return Ok((x | ((byte as u64) << shift), i + 1));
        }
        x |= ((byte & 0x7f) as u64) << shift;
        shift += 7;
    }
    Err(DecodeError::BadVarint)
}
