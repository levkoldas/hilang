//! LIR validation (`validate_module`, assigned-before-read, TAL LIR register
//! typing), value-graph translation validation (`value_graph`, `prove_value_graph`),
//! proof memoization, and the complete MIR `claim_checkers()` registry for
//! `hi_cert::ReflCert`.

use std::sync::LazyLock;

use dashmap::DashMap;
use foldhash::fast::RandomState;
use hi_base::{DetHashMap, Idx, VgNodeId, det_map};
use hi_cert::{CertError, CheckerMap, claim_checker};
use hi_hash::Hash;
use hi_vg::{
    Graph, VgOp, commuted_pair, encode_proof, intern_text, memory_neutral, resolve_sym, world_text,
};
use rayon::prelude::*;

use crate::cfg::CfgInfo;
use crate::effects::{CallSummaries, check_call_summary_payload};
use crate::ops::{
    check_inst, check_term, eval_op, for_each_term_use, for_each_use, is_speculatable, max_vreg,
    safe_divisor,
};
use crate::postopt::{check_bpf_stack_payload, check_overflow_payload};
use crate::ranges::check_ranges_payload;
use crate::regalloc::check_equations_payload;
use crate::regfile::{RegFile, clobber_mask, reg_file_of};
use crate::ssa::{ValType, result_type, type_error, verify_calls};
use crate::text::{format_block, format_function, format_header, parse_function};
use crate::types::{
    Block, Cond, Function, Inst, MirError, Module, Opcode, PassValidation, PhiArg, REL_BLOCK_ORDER,
    REL_BPF_STACK, REL_CALL_SUMMARY, REL_CHECKED, REL_CONST_RESULT, REL_EQUATIONS, REL_OVERFLOW,
    REL_RANGES, REL_REFERENCE, REL_VALUE_GRAPH, REL_WITNESS, RuleClaim, STAGE_LIR, Term, TermKind,
    Value,
};

type VgProofCache = DashMap<(Hash, Hash), Option<Vec<u8>>, RandomState>;

/// Process-local memo cache for value-graph translation validation proofs.
static VG_PROOF_CACHE: LazyLock<VgProofCache> =
    LazyLock::new(|| DashMap::with_hasher(RandomState::default()));

/// Clears the process-local translation-validation proof cache.
pub fn clear_vg_proof_cache() {
    VG_PROOF_CACHE.clear();
}

// ---------------------------------------------------------------------------
// Value-Graph Translation Validation (`value_graph`, `prove_value_graph`)
// ---------------------------------------------------------------------------

const VG_WORLD_REG: i32 = -1;
const VG_MEMORY_REG: i32 = -2;
const VG_PHI_REG: i32 = -3;
const VG_WORLD_SHAPE: u64 = 3;
const VG_DEFAULT_BUDGET: usize = 1 << 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum VgSort {
    Value,
    Memory,
    World,
}

fn vg_sort_of(reg: i32) -> VgSort {
    match reg {
        VG_WORLD_REG => VgSort::World,
        VG_MEMORY_REG => VgSort::Memory,
        _ => VgSort::Value,
    }
}

fn mir_op_to_vg(op: Opcode) -> VgOp {
    match op {
        Opcode::Add => VgOp::Add,
        Opcode::Sub => VgOp::Sub,
        Opcode::Mul => VgOp::Mul,
        Opcode::MulHi => VgOp::MulHi,
        Opcode::UMulHi => VgOp::UMulHi,
        Opcode::Div => VgOp::Div,
        Opcode::Mod => VgOp::Mod,
        Opcode::And => VgOp::And,
        Opcode::Or => VgOp::Or,
        Opcode::Xor => VgOp::Xor,
        Opcode::Shl => VgOp::Shl,
        Opcode::Sar => VgOp::Sar,
        Opcode::AndNot => VgOp::AndNot,
        Opcode::SetEq => VgOp::SetEq,
        Opcode::SetNe => VgOp::SetNe,
        Opcode::SetLt => VgOp::SetLt,
        Opcode::SetLe => VgOp::SetLe,
        Opcode::SetGt => VgOp::SetGt,
        Opcode::SetGe => VgOp::SetGe,
        Opcode::Popcnt => VgOp::Popcnt,
        Opcode::Clz => VgOp::Clz,
        Opcode::Ctz => VgOp::Ctz,
        Opcode::FAdd => VgOp::FAdd,
        Opcode::FSub => VgOp::FSub,
        Opcode::FMul => VgOp::FMul,
        Opcode::FDiv => VgOp::FDiv,
        Opcode::FSqrt => VgOp::FSqrt,
        Opcode::FEq => VgOp::FEq,
        Opcode::FNe => VgOp::FNe,
        Opcode::FLt => VgOp::FLt,
        Opcode::FLe => VgOp::FLe,
        Opcode::IntToFloat => VgOp::IToF,
        Opcode::FloatToInt => VgOp::FToI,
        Opcode::AddChecked => VgOp::AddCk,
        Opcode::SubChecked => VgOp::SubCk,
        Opcode::MulChecked => VgOp::MulCk,
        Opcode::Load => VgOp::Load,
        Opcode::LoadByte => VgOp::LoadB,
        Opcode::Store => VgOp::Store,
        Opcode::StoreByte => VgOp::StoreB,
        Opcode::Call => VgOp::Call,
        Opcode::CallIndirect => VgOp::CallI,
        Opcode::Atomic => VgOp::Atomic,
        Opcode::Alloc => VgOp::Alloc,
        Opcode::Vector => VgOp::Vector,
        Opcode::HeapReset => VgOp::HeapReset,
        Opcode::RegionExit => VgOp::RegionExit,
        Opcode::FreeTop => VgOp::FreeTop,
        other => VgOp::from_name(other.as_str()),
    }
}

/// Normalizes trivial phis (single non-self incoming value) and pure constant
/// instructions so minor SSA/constant cleanup meets identically in the VG.
fn phis_simplified(func: &Function) -> Function {
    let mut f = func.clone();
    for _ in 0..8 {
        let mut subst: DetHashMap<u32, Value> = det_map();
        for b in &f.blocks {
            for inst in &b.insts {
                let Value::VReg(dst) = inst.dst else { continue };
                if inst.op == Opcode::Phi {
                    let mut uniq: Option<Value> = None;
                    let mut ok = true;
                    for a in inst.phi_args() {
                        if a.value == inst.dst {
                            continue;
                        }
                        match uniq {
                            None => uniq = Some(a.value),
                            Some(u) if u == a.value => {}
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && let Some(v) = uniq {
                        subst.insert(dst, v);
                    }
                } else if is_speculatable(inst)
                    && let Value::Imm(av) = inst.a
                {
                    let bv = inst.b.as_imm().unwrap_or(0);
                    if let Some(res) = eval_op(inst.op, av, bv) {
                        subst.insert(dst, Value::Imm(res));
                    }
                }
            }
        }
        if subst.is_empty() {
            break;
        }
        // Only apply when `dst` is defined once (SSA form).
        let mut def_count: DetHashMap<u32, usize> = det_map();
        for b in &f.blocks {
            for inst in &b.insts {
                if let Value::VReg(id) = inst.dst {
                    *def_count.entry(id).or_insert(0) += 1;
                }
            }
        }
        subst.retain(|id, _| def_count.get(id).copied() == Some(1));
        if subst.is_empty() {
            break;
        }
        for b in &mut f.blocks {
            b.insts.retain(|inst| {
                !matches!(inst.dst, Value::VReg(id) if subst.contains_key(&id))
            });
        }
        crate::cfg::apply_vreg_subst(&mut f, &subst);
    }
    f
}

/// Duplicates shared return blocks (other than entry) into each predecessor
/// that branches unconditionally to them, exposing phi-join tail calls for
/// value-graph normalization.
fn returns_copied(func: &Function) -> Function {
    let has_self_call = func.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| i.op == Opcode::Call && i.target == func.name)
    });
    if !has_self_call || func.blocks.len() <= 1 {
        return func.clone();
    }
    const EXPAND_LIMIT: usize = 512;
    let mut out = func.clone();
    let mut size: usize = out.blocks.iter().map(|b| b.insts.len()).sum();
    let mut next_vr = max_vreg(&out) + 1;

    for _ in 0..8 {
        let mut changed = false;
        let nb = out.blocks.len();
        for ji in 1..nb {
            if out.blocks[ji].term.kind != TermKind::Return {
                continue;
            }
            let copyable = out.blocks[ji].insts.iter().all(|i| {
                i.op != Opcode::LoadParam
                    && matches!(i.dst, Value::VReg(_) | Value::None)
            });
            if !copyable {
                continue;
            }
            let j_label = out.blocks[ji].label.clone();
            let j_insts = out.blocks[ji].insts.clone();
            let j_term = out.blocks[ji].term.clone();
            for pi in 0..out.blocks.len() {
                if pi == ji
                    || out.blocks[pi].term.kind != TermKind::Branch
                    || out.blocks[pi].term.then_label != j_label
                {
                    continue;
                }
                if size + j_insts.len() > EXPAND_LIMIT {
                    return func.clone();
                }
                size += j_insts.len();
                let pred_lbl = out.blocks[pi].label.clone();
                let mut rename: DetHashMap<u32, Value> = det_map();
                let mut copied: Vec<Inst> = Vec::with_capacity(j_insts.len());
                for inst in &j_insts {
                    if inst.op == Opcode::Phi {
                        if let Value::VReg(did) = inst.dst {
                            let val = inst
                                .phi_args()
                                .iter()
                                .find(|a| a.pred == pred_lbl)
                                .map_or(Value::Imm(0), |a| a.value);
                            rename.insert(did, val);
                        }
                        continue;
                    }
                    let mut ci = inst.clone();
                    let remap = |v: &mut Value, r: &DetHashMap<u32, Value>| {
                        if let Value::VReg(id) = *v
                            && let Some(&nv) = r.get(&id)
                        {
                            *v = nv;
                        }
                    };
                    crate::ops::for_each_use_mut(&mut ci, |v| remap(v, &rename));
                    if let Value::VReg(did) = ci.dst {
                        let fresh = Value::VReg(next_vr);
                        next_vr += 1;
                        rename.insert(did, fresh);
                        ci.dst = fresh;
                    }
                    copied.push(ci);
                }
                let mut new_term = j_term.clone();
                crate::ops::for_each_term_use_mut(&mut new_term, |v| {
                    if let Value::VReg(id) = *v
                        && let Some(&nv) = rename.get(&id)
                    {
                        *v = nv;
                    }
                });
                out.blocks[pi].insts.extend(copied);
                out.blocks[pi].term = new_term;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    crate::cfg::remove_unreachable_blocks(&mut out);
    out
}

/// Rewrites direct self-recursive tail calls (including phi-join and
/// accumulator-form tail calls) into a natural loop so `eliminate_tail_recursion`
/// meets its pre-pass VG.
fn tail_calls_as_loops(func: Function) -> Function {
    if func.blocks.is_empty() || func.params.is_empty() {
        return func;
    }
    let copied = returns_copied(&func);
    // First try full tail-recursion normalization (handles both direct and
    // associative-commutative accumulator self tail calls!).
    let mut tre = copied.clone();
    let mut dummy = crate::types::Report::default();
    if crate::cfg::eliminate_tail_recursion(&mut tre, &mut dummy) {
        return tre;
    }
    // Fallback direct-tail-call rewrite on the original function.
    let func = copied;
    // Check if any block ends with a direct self-recursive tail call.
    let mut tail_blocks: Vec<usize> = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        if b.term.kind == TermKind::Return
            && let Some(last) = b.insts.last()
            && last.op == Opcode::Call
            && last.target == func.name
            && last.args.len() == func.params.len()
            && last.dst == b.term.value
            && matches!(last.dst, Value::VReg(_))
        {
            tail_blocks.push(bi);
        }
    }
    if tail_blocks.is_empty() {
        return func;
    }
    // Entry block must have no incoming predecessors (otherwise entry is already a loop header).
    let entry_lbl = func.blocks[0].label.clone();
    for b in &func.blocks {
        if b.term.then_label == entry_lbl || b.term.else_label == entry_lbl {
            return func;
        }
    }
    // Find initial LoadParam registers in entry block.
    let mut param_vregs: Vec<Option<u32>> = vec![None; func.params.len()];
    let mut load_param_indices: Vec<usize> = Vec::new();
    for (ii, inst) in func.blocks[0].insts.iter().enumerate() {
        if inst.op == Opcode::LoadParam
            && let (Value::VReg(dst), Some(idx)) = (inst.dst, inst.b.as_imm())
            && (idx as usize) < func.params.len()
        {
            param_vregs[idx as usize] = Some(dst);
            load_param_indices.push(ii);
        }
    }
    if load_param_indices.is_empty() {
        return func;
    }

    let mut f = func;
    let mut next_vr = max_vreg(&f) + 1;
    let pre_lbl = "__vg_tail_pre".to_owned();
    let header_lbl = f.blocks[0].label.clone();

    let mut pre_insts: Vec<Inst> = Vec::new();
    let mut init_vregs: Vec<Value> = vec![Value::Imm(0); f.params.len()];
    for (pi, slot) in init_vregs.iter_mut().enumerate() {
        if param_vregs[pi].is_some() {
            let v = Value::VReg(next_vr);
            next_vr += 1;
            pre_insts.push(Inst {
                op: Opcode::LoadParam,
                dst: v,
                b: Value::Imm(pi as u64),
                ..Inst::default()
            });
            *slot = v;
        }
    }

    // Collect tail-call arguments and convert tail-call blocks into branches to header.
    let mut tail_args: Vec<(String, Vec<Value>)> = Vec::with_capacity(tail_blocks.len());
    for &bi in &tail_blocks {
        let lbl = f.blocks[bi].label.clone();
        let call = f.blocks[bi].insts.pop().unwrap();
        let args: Vec<Value> = call.args.into_iter().collect();
        f.blocks[bi].term = Term::branch(header_lbl.clone());
        tail_args.push((lbl, args));
    }

    // Replace entry's LoadParams with Phis at the loop header.
    let mut header_phis: Vec<Inst> = Vec::new();
    for (pi, pv) in param_vregs.iter().enumerate() {
        let Some(dst_id) = *pv else { continue };
        let mut phi_args = Vec::with_capacity(1 + tail_args.len());
        phi_args.push(PhiArg {
            pred: pre_lbl.clone(),
            value: init_vregs[pi],
        });
        for (tlbl, args) in &tail_args {
            phi_args.push(PhiArg {
                pred: tlbl.clone(),
                value: args[pi],
            });
        }
        header_phis.push(Inst {
            op: Opcode::Phi,
            dst: Value::VReg(dst_id),
            phi: Some(Box::new(phi_args)),
            ..Inst::default()
        });
    }

    let mut new_header_insts = header_phis;
    for (ii, inst) in f.blocks[0].insts.drain(..).enumerate() {
        if !load_param_indices.contains(&ii) {
            new_header_insts.push(inst);
        }
    }
    f.blocks[0].insts = new_header_insts;
    let pre_block = Block {
        label: pre_lbl,
        insts: pre_insts,
        term: Term::branch(header_lbl),
        cold: false,
        hot: false,
    };
    f.blocks.insert(0, pre_block);
    f
}

#[derive(Clone)]
enum VgIncoming {
    Reg(i32),
    Phi(DetHashMap<usize, Value>),
}

#[derive(Clone)]
struct VgMuPatch {
    mu: VgNodeId,
    init: VgNodeId,
    loop_idx: usize,
    incoming: VgIncoming,
}

#[derive(Clone)]
struct VgExitPath {
    origin: Option<usize>,
    chain: Vec<usize>,
}

#[derive(Clone, Copy)]
struct VgEdge {
    from: usize,
    via: usize,
    /// Immediate predecessor of the join block on this forwarded edge (for Phi lookup).
    pred_at_join: usize,
}

struct VgBuilder<'a> {
    g: &'a mut Graph,
    func: &'a Function,
    cfg: &'a CfgInfo,
    calls: Option<&'a CallSummaries>,
    budget: usize,
    by_label: Vec<usize>,
    block_preds: Vec<Vec<usize>>,
    block_state: Vec<u8>,
    block_defs: Vec<DetHashMap<i32, VgNodeId>>,
    block_reach: Vec<Option<VgNodeId>>,
    block_edge: Vec<[Option<VgNodeId>; 2]>,
    loop_of: Vec<Option<usize>>,
    loop_parent: Vec<Option<usize>>,
    loop_depth: Vec<u32>,
    loop_entries: Vec<Vec<usize>>,
    loop_defs: Vec<DetHashMap<i32, bool>>,
    loop_entry_cond: Vec<Option<VgNodeId>>,
    loop_exit_cond: Vec<Option<VgNodeId>>,
    loop_exit_visiting: Vec<bool>,
    patches: Vec<VgMuPatch>,
    world0: Option<VgNodeId>,
    none_node: Option<VgNodeId>,
    known: DetHashMap<VgNodeId, Option<u64>>,
    shapes: Vec<u64>,
    variance: DetHashMap<u64, Vec<u8>>,
    failed: bool,
}

impl<'a> VgBuilder<'a> {
    fn konst(&mut self, v: u64) -> VgNodeId {
        let id = self.g.add_node(VgOp::Const, v, None, &[]);
        self.known.insert(id, Some(v));
        id
    }

    fn world0(&mut self) -> VgNodeId {
        if let Some(w) = self.world0 {
            return w;
        }
        let w = self.g.add_node(VgOp::World0, 0, None, &[]);
        self.world0 = Some(w);
        w
    }

    fn none_node(&mut self) -> VgNodeId {
        if let Some(n) = self.none_node {
            return n;
        }
        let n = self.g.add_node(VgOp::None, 0, None, &[]);
        self.none_node = Some(n);
        n
    }

    fn constant_node(&mut self, x: VgNodeId) -> Option<u64> {
        if let Some(&k) = self.known.get(&x) {
            return k;
        }
        let res = {
            let n = self.g.node(x);
            if n.op == VgOp::Const { Some(n.imm) } else { None }
        };
        self.known.insert(x, res);
        res
    }

    fn is_zero(&mut self, x: VgNodeId) -> bool {
        self.constant_node(x) == Some(0)
    }

    fn is_one(&self, x: VgNodeId) -> bool {
        let n = self.g.node(x);
        n.op == VgOp::Const && n.imm == 1
    }

    fn is_compare(&self, x: VgNodeId) -> bool {
        matches!(
            self.g.node(x).op,
            VgOp::SetEq
                | VgOp::SetNe
                | VgOp::SetLt
                | VgOp::SetLe
                | VgOp::SetGt
                | VgOp::SetGe
                | VgOp::FEq
                | VgOp::FNe
                | VgOp::FLt
                | VgOp::FLe
        )
    }

    fn is_bool_node(&self, x: VgNodeId) -> bool {
        let n = self.g.node(x);
        match n.op {
            VgOp::Const => n.imm <= 1,
            VgOp::SetEq
            | VgOp::SetNe
            | VgOp::SetLt
            | VgOp::SetLe
            | VgOp::SetGt
            | VgOp::SetGe
            | VgOp::FEq
            | VgOp::FNe
            | VgOp::FLt
            | VgOp::FLe => true,
            VgOp::Xor => n.kids.len() == 2 && self.is_one(n.kids[1]) && self.is_bool_node(n.kids[0]),
            VgOp::And | VgOp::Or => {
                n.kids.len() == 2 && self.is_bool_node(n.kids[0]) && self.is_bool_node(n.kids[1])
            }
            _ => false,
        }
    }

    fn op(&mut self, op: VgOp, kids: &[VgNodeId]) -> VgNodeId {
        if kids.len() == 2
            && let (Some(a), Some(b)) = (self.constant_node(kids[0]), self.constant_node(kids[1]))
        {
            let folded = match op {
                VgOp::Add => Some(a.wrapping_add(b)),
                VgOp::Sub => Some(a.wrapping_sub(b)),
                VgOp::Mul => Some(a.wrapping_mul(b)),
                VgOp::And => Some(a & b),
                VgOp::Or => Some(a | b),
                VgOp::Xor => Some(a ^ b),
                VgOp::Shl => Some(a.wrapping_shl((b & 63) as u32)),
                VgOp::Sar => Some(((a as i64).wrapping_shr((b & 63) as u32)) as u64),
                VgOp::SetEq => Some(u64::from(a == b)),
                VgOp::SetNe => Some(u64::from(a != b)),
                VgOp::SetLt => Some(u64::from((a as i64) < (b as i64))),
                VgOp::SetLe => Some(u64::from((a as i64) <= (b as i64))),
                VgOp::SetGt => Some(u64::from((a as i64) > (b as i64))),
                VgOp::SetGe => Some(u64::from((a as i64) >= (b as i64))),
                _ => None,
            };
            if let Some(v) = folded {
                return self.konst(v);
            }
        }
        self.g.add_node(op, 0, None, kids)
    }

    fn not(&mut self, x: VgNodeId) -> VgNodeId {
        if let Some(k) = self.constant_node(x) {
            return self.konst(u64::from(k == 0));
        }
        {
            let n = self.g.node(x);
            if n.op == VgOp::Xor && n.kids.len() == 2 && self.is_one(n.kids[1]) {
                return n.kids[0];
            }
        }
        let one = self.konst(1);
        self.op(VgOp::Xor, &[x, one])
    }

    fn and(&mut self, a: VgNodeId, b: VgNodeId) -> VgNodeId {
        if a == b {
            return a;
        }
        if self.is_zero(a) || self.is_zero(b) {
            return self.konst(0);
        }
        if self.is_one(a) {
            return b;
        }
        if self.is_one(b) {
            return a;
        }
        if self.negation(a, b) {
            return self.konst(0);
        }
        self.op(VgOp::And, &[a, b])
    }

    fn gamma(&mut self, mut c: VgNodeId, mut t: VgNodeId, mut f: VgNodeId, world: bool) -> VgNodeId {
        if t == f {
            return t;
        }
        if let Some(k) = self.constant_node(c) {
            return if k != 0 { t } else { f };
        }
        {
            let n = self.g.node(c);
            if n.op == VgOp::Xor
                && n.kids.len() == 2
                && self.is_one(n.kids[1])
                && self.is_compare(n.kids[0])
            {
                c = n.kids[0];
                std::mem::swap(&mut t, &mut f);
            }
        }
        self.g.add_node(VgOp::Gamma, 0, world_text(world), &[c, t, f])
    }

    fn compare(&mut self, c: Cond, x: VgNodeId, y: VgNodeId) -> VgNodeId {
        if let Some(u) = self.constant_node(x) {
            let v_opt = if c == Cond::NZ {
                Some(0)
            } else {
                self.constant_node(y)
            };
            if let Some(v) = v_opt {
                return self.konst(u64::from(c.holds(u, v)));
            }
        }
        match c {
            Cond::NZ => {
                if self.is_bool_node(x) {
                    x
                } else {
                    let z = self.konst(0);
                    let eq = self.op(VgOp::SetEq, &[x, z]);
                    self.not(eq)
                }
            }
            Cond::Eq => self.op(VgOp::SetEq, &[x, y]),
            Cond::Ne => {
                let eq = self.op(VgOp::SetEq, &[x, y]);
                self.not(eq)
            }
            Cond::Lt => self.op(VgOp::SetLt, &[x, y]),
            Cond::Gt => self.op(VgOp::SetLt, &[y, x]),
            Cond::Le => {
                let gt = self.op(VgOp::SetLt, &[y, x]);
                self.not(gt)
            }
            Cond::Ge => {
                let lt = self.op(VgOp::SetLt, &[x, y]);
                self.not(lt)
            }
            Cond::TestZ => {
                let a = self.op(VgOp::And, &[x, y]);
                let z = self.konst(0);
                self.op(VgOp::SetEq, &[a, z])
            }
            Cond::TestNZ => {
                let a = self.op(VgOp::And, &[x, y]);
                let z = self.konst(0);
                let eq = self.op(VgOp::SetEq, &[a, z]);
                self.not(eq)
            }
        }
    }

    fn call_kind(&self, inst: &Inst) -> u8 {
        // 0 = pure value (CallV), 1 = read-only (CallR), 2 = effect (Call)
        if inst.op != Opcode::Call {
            return 2;
        }
        let Some(cs) = self.calls.and_then(|c| c.get(&inst.target)) else {
            return 2;
        };
        if cs.writes_mem || cs.allocates || cs.traps || cs.io {
            2
        } else if cs.reads_mem {
            1
        } else {
            0
        }
    }

    fn is_effect(&self, inst: &Inst) -> bool {
        match inst.op {
            Opcode::Phi
            | Opcode::Mov
            | Opcode::LoadParam
            | Opcode::Select
            | Opcode::DataAddr
            | Opcode::FuncAddr
            | Opcode::Argv
            | Opcode::Prefetch
            | Opcode::FrameAddr
            | Opcode::Load
            | Opcode::LoadByte => false,
            Opcode::Div | Opcode::Mod => !safe_divisor(inst.b),
            Opcode::Call => self.call_kind(inst) == 2,
            _ => !is_speculatable(inst),
        }
    }

    fn writes_memory(&self, inst: &Inst) -> bool {
        if !self.is_effect(inst) {
            return false;
        }
        if inst.op == Opcode::Call
            && let Some(cs) = self.calls.and_then(|c| c.get(&inst.target))
        {
            return cs.writes_mem || cs.io;
        }
        let vop = mir_op_to_vg(inst.op);
        !memory_neutral(vop, 0, intern_text(&inst.target))
    }

    fn index_loop_definitions(&mut self) {
        for &bi in &self.cfg.rpo {
            let Some(li) = self.loop_of[bi] else {
                continue;
            };
            for inst in &self.func.blocks[bi].insts {
                let eff = self.is_effect(inst);
                if let Value::VReg(id) = inst.dst {
                    self.loop_defs[li].insert(id as i32, true);
                }
                if inst.dst.is_stack_slot() || eff {
                    self.loop_defs[li].insert(VG_WORLD_REG, true);
                }
                if inst.dst.is_stack_slot() || self.writes_memory(inst) {
                    self.loop_defs[li].insert(VG_MEMORY_REG, true);
                }
            }
        }
        let mut by_depth: Vec<usize> = (0..self.cfg.loops.len()).collect();
        by_depth.sort_by(|&a, &b| self.loop_depth[b].cmp(&self.loop_depth[a]));
        for li in by_depth {
            if let Some(parent) = self.loop_parent[li] {
                let keys: Vec<i32> = self.loop_defs[li].keys().copied().collect();
                for k in keys {
                    self.loop_defs[parent].insert(k, true);
                }
            }
        }
    }

    fn start(&mut self, reg: i32) -> VgNodeId {
        if reg == VG_WORLD_REG || reg == VG_MEMORY_REG {
            return self.world0();
        }
        if reg < 0 {
            return self.konst(0);
        }
        self.g.add_node(VgOp::Entry, reg as u64, None, &[])
    }

    fn header(&self, bi: usize) -> Option<usize> {
        let li = self.loop_of[bi]?;
        (self.cfg.loops[li].header == bi).then_some(li)
    }

    fn load(&mut self, op: Opcode, mut m: VgNodeId, a: VgNodeId, i: VgNodeId) -> VgNodeId {
        if op == Opcode::Load {
            loop {
                let w = self.g.node(m);
                if w.op != VgOp::Proj || w.imm != 1 || w.kids.is_empty() {
                    break;
                }
                let st_id = w.kids[0];
                let st = self.g.node(st_id);
                if st.op != VgOp::Store || st.kids.len() < 4 || st.kids[1] != a {
                    break;
                }
                if st.kids[2] == i {
                    return st.kids[3];
                }
                if self.g.node(i).op != VgOp::Const || self.g.node(st.kids[2]).op != VgOp::Const {
                    break;
                }
                m = st.kids[0];
            }
        }
        let vop = if op == Opcode::LoadByte {
            VgOp::LoadB
        } else {
            VgOp::Load
        };
        self.g.add_node(vop, 0, None, &[m, a, i])
    }

    fn byte_address(&mut self, base: VgNodeId, index: VgNodeId) -> (VgNodeId, VgNodeId) {
        let mut terms = Vec::new();
        let mut off = 0u64;
        fn walk(g: &Graph, x: VgNodeId, terms: &mut Vec<VgNodeId>, off: &mut u64) {
            let n = g.node(x);
            if n.op == VgOp::Const {
                *off = off.wrapping_add(n.imm);
            } else if n.op == VgOp::Add && n.kids.len() == 2 {
                walk(g, n.kids[0], terms, off);
                walk(g, n.kids[1], terms, off);
            } else {
                terms.push(x);
            }
        }
        walk(self.g, base, &mut terms, &mut off);
        walk(self.g, index, &mut terms, &mut off);
        if terms.is_empty() {
            return (self.konst(off), self.konst(0));
        }
        terms.sort_by(|&a, &b| {
            let na = self.g.node(a);
            let nb = self.g.node(b);
            na.op
                .cmp(&nb.op)
                .then(na.text.cmp(&nb.text))
                .then(na.imm.cmp(&nb.imm))
        });
        let mut sum = terms[0];
        for &t in &terms[1..] {
            sum = self.g.add_node(VgOp::Add, 0, None, &[sum, t]);
        }
        (sum, self.konst(off))
    }

    fn evaluate_insts(
        &mut self,
        bi: usize,
        cur: &mut DetHashMap<i32, VgNodeId>,
        path: Option<&VgExitPath>,
    ) {
        let insts = &self.func.blocks[bi].insts;
        for inst in insts {
            if self.failed {
                return;
            }
            if inst.op == Opcode::Prefetch {
                continue;
            }
            let val = self.eval_one_inst(bi, inst, cur, path);
            match inst.dst {
                Value::VReg(id) => {
                    if let Some(v) = val {
                        cur.insert(id as i32, v);
                    }
                }
                Value::StackSlot(off) => {
                    if let Some(v) = val {
                        let w = self.read_cur(bi, cur, path, VG_WORLD_REG);
                        let o = self.konst(off as u64);
                        let nw = self.op(VgOp::SlotStore, &[w, o, v]);
                        cur.insert(VG_WORLD_REG, nw);
                        cur.insert(VG_MEMORY_REG, nw);
                    }
                }
                _ => {}
            }
        }
    }

    fn read_cur(
        &mut self,
        bi: usize,
        cur: &mut DetHashMap<i32, VgNodeId>,
        path: Option<&VgExitPath>,
        reg: i32,
    ) -> VgNodeId {
        if let Some(&v) = cur.get(&reg) {
            return v;
        }
        let v = if let Some(p) = path {
            if let Some(orig) = p.origin {
                let end_v = self.read_end(reg, orig);
                self.lift(end_v, self.loop_of[orig], None, vg_sort_of(reg))
            } else {
                self.start(reg)
            }
        } else {
            self.read_start(reg, bi)
        };
        cur.insert(reg, v);
        v
    }

    fn read_val(
        &mut self,
        bi: usize,
        cur: &mut DetHashMap<i32, VgNodeId>,
        path: Option<&VgExitPath>,
        v: Value,
    ) -> VgNodeId {
        match v {
            Value::Imm(c) => self.konst(c),
            Value::VReg(id) => self.read_cur(bi, cur, path, id as i32),
            Value::StackSlot(off) => {
                let m = self.read_cur(bi, cur, path, VG_MEMORY_REG);
                let o = self.konst(off as u64);
                self.op(VgOp::SlotLoad, &[m, o])
            }
            Value::None => self.konst(0),
        }
    }

    fn read_eff_val(
        &mut self,
        bi: usize,
        cur: &mut DetHashMap<i32, VgNodeId>,
        path: Option<&VgExitPath>,
        v: Value,
    ) -> VgNodeId {
        if v.is_none() {
            self.none_node()
        } else {
            self.read_val(bi, cur, path, v)
        }
    }

    fn eval_phi(
        &mut self,
        bi: usize,
        inst: &Inst,
        cur: &mut DetHashMap<i32, VgNodeId>,
        path: Option<&VgExitPath>,
    ) -> VgNodeId {
        let mut phi_map: DetHashMap<usize, Value> = det_map();
        for a in inst.phi_args() {
            if let Some(&pi) = self.cfg.index.get(&a.pred) {
                phi_map.insert(pi, a.value);
            }
        }
        if let Some(p) = path {
            // On an exit path, block `bi` was entered from its immediate predecessor on `path`.
            let pos = p.chain.iter().position(|&b| b == bi);
            let pred_bi = match pos {
                Some(0) => p.origin,
                Some(k) => Some(p.chain[k - 1]),
                None => None,
            };
            if let Some(pbi) = pred_bi
                && let Some(&val) = phi_map.get(&pbi)
            {
                if p.origin == Some(pbi) {
                    let ev = self.value_at_end(val, pbi);
                    return self.lift(ev, self.loop_of[pbi], None, VgSort::Value);
                }
                return self.read_val(bi, cur, path, val);
            }
            return self.konst(0);
        }
        if let Some(li) = self.header(bi) {
            let entries = self.loop_entries[li].clone();
            let parent = self.loop_parent[li];
            let incoming = VgIncoming::Phi(phi_map);
            let init = if bi == 0 || entries.is_empty() {
                self.konst(0)
            } else {
                self.join(bi, &entries, parent, &incoming)
            };
            let depth = self.loop_depth[li] as u64;
            let mu = self.g.placeholder(VgOp::Mu, depth, None);
            self.patches.push(VgMuPatch {
                mu,
                init,
                loop_idx: li,
                incoming,
            });
            return mu;
        }
        let preds = self.block_preds[bi].clone();
        if preds.is_empty() {
            return self.konst(0);
        }
        let incoming = VgIncoming::Phi(phi_map);
        self.join(bi, &preds, self.loop_of[bi], &incoming)
    }

    fn eval_one_inst(
        &mut self,
        bi: usize,
        inst: &Inst,
        cur: &mut DetHashMap<i32, VgNodeId>,
        path: Option<&VgExitPath>,
    ) -> Option<VgNodeId> {
        match inst.op {
            Opcode::Phi => Some(self.eval_phi(bi, inst, cur, path)),
            Opcode::Mov => Some(self.read_val(bi, cur, path, inst.a)),
            Opcode::LoadParam => {
                let idx = inst.b.as_imm().unwrap_or(0);
                if (idx as usize) < self.func.params.len() {
                    Some(self.g.add_node(VgOp::Param, idx, None, &[]))
                } else {
                    Some(self.konst(0))
                }
            }
            Opcode::DataAddr => {
                Some(self.g.add_node(VgOp::DataAddr, 0, intern_text(&inst.target), &[]))
            }
            Opcode::FuncAddr => {
                Some(self.g.add_node(VgOp::FuncAddr, 0, intern_text(&inst.target), &[]))
            }
            Opcode::FrameAddr => {
                let off = inst.b.as_imm().unwrap_or(0);
                Some(self.g.add_node(VgOp::from_name("frameaddr"), off, None, &[]))
            }
            Opcode::Argv => Some(self.g.add_node(VgOp::Argv, 0, None, &[])),
            Opcode::Select => {
                let a = self.read_val(bi, cur, path, inst.a);
                let b = if inst.cmp == Cond::NZ {
                    self.konst(0)
                } else {
                    self.read_val(bi, cur, path, inst.b)
                };
                let c = self.read_val(bi, cur, path, inst.c);
                let d = self.read_val(bi, cur, path, inst.d);
                let cond = self.compare(inst.cmp, a, b);
                Some(self.gamma(cond, c, d, false))
            }
            Opcode::Load | Opcode::LoadByte => {
                let m = self.read_cur(bi, cur, path, VG_MEMORY_REG);
                let a = self.read_eff_val(bi, cur, path, inst.a);
                let idx = self.read_eff_val(bi, cur, path, inst.b);
                let (a, idx) = if inst.op == Opcode::LoadByte {
                    self.byte_address(a, idx)
                } else {
                    (a, idx)
                };
                Some(self.load(inst.op, m, a, idx))
            }
            Opcode::Call if self.call_kind(inst) == 0 => {
                let mut kids = Vec::with_capacity(inst.args.len());
                for &av in &inst.args {
                    kids.push(self.read_val(bi, cur, path, av));
                }
                Some(self.g.add_node(VgOp::CallV, 0, intern_text(&inst.target), &kids))
            }
            Opcode::Call if self.call_kind(inst) == 1 => {
                let m = self.read_cur(bi, cur, path, VG_MEMORY_REG);
                let mut kids = Vec::with_capacity(1 + inst.args.len());
                kids.push(m);
                for &av in &inst.args {
                    kids.push(self.read_val(bi, cur, path, av));
                }
                Some(self.g.add_node(VgOp::CallR, 0, intern_text(&inst.target), &kids))
            }
            _ if !self.is_effect(inst) => {
                if let Some(c) = Cond::of_set_op(inst.op) {
                    let a = self.read_val(bi, cur, path, inst.a);
                    let b = self.read_val(bi, cur, path, inst.b);
                    return Some(self.compare(c, a, b));
                }
                let a = self.read_val(bi, cur, path, inst.a);
                let unary = matches!(
                    inst.op,
                    Opcode::Popcnt
                        | Opcode::Clz
                        | Opcode::Ctz
                        | Opcode::FSqrt
                        | Opcode::IntToFloat
                        | Opcode::FloatToInt
                );
                if unary {
                    return Some(self.op(mir_op_to_vg(inst.op), &[a]));
                }
                if inst.op == Opcode::Sub
                    && let Value::Imm(imm) = inst.b
                {
                    let neg = self.konst(imm.wrapping_neg());
                    return Some(self.op(VgOp::Add, &[a, neg]));
                }
                let b = self.read_val(bi, cur, path, inst.b);
                Some(self.op(mir_op_to_vg(inst.op), &[a, b]))
            }
            _ => {
                let w = self.read_cur(bi, cur, path, VG_WORLD_REG);
                let mut kids = Vec::with_capacity(5 + inst.args.len());
                kids.push(w);
                kids.push(self.read_eff_val(bi, cur, path, inst.a));
                kids.push(self.read_eff_val(bi, cur, path, inst.b));
                kids.push(self.read_eff_val(bi, cur, path, inst.c));
                kids.push(self.read_eff_val(bi, cur, path, inst.d));
                for &av in &inst.args {
                    kids.push(self.read_eff_val(bi, cur, path, av));
                }
                if inst.op == Opcode::StoreByte {
                    let (ba, bi_n) = self.byte_address(kids[1], kids[2]);
                    kids[1] = ba;
                    kids[2] = bi_n;
                    let mask = self.konst(255);
                    kids[3] = self.op(VgOp::And, &[kids[3], mask]);
                }
                let op = match inst.op {
                    Opcode::RegionEnter => Opcode::HeapMark,
                    Opcode::RegionExit => Opcode::HeapReset,
                    other => other,
                };
                let vop = mir_op_to_vg(op);
                let txt = intern_text(&inst.target);
                let mut imm = 0u64;
                if inst.op == Opcode::Call
                    && let Some(cs) = self.calls.and_then(|c| c.get(&inst.target))
                    && !cs.writes_mem
                    && !cs.io
                {
                    imm = 1u64 << 63; // summarized call with call_writes == 0
                    if !cs.traps {
                        imm |= 1u64 << 62; // total call (erasable by hi-vg)
                    }
                }
                let eff = self.g.add_node(vop, imm, txt, &kids);
                let nw = self.g.add_node(VgOp::Proj, 1, None, &[eff]);
                cur.insert(VG_WORLD_REG, nw);
                if self.writes_memory(inst) {
                    cur.insert(VG_MEMORY_REG, nw);
                }
                Some(self.g.add_node(VgOp::Proj, 0, None, &[eff]))
            }
        }
    }

    fn exit_paths(&self, x: usize) -> Vec<VgExitPath> {
        let mut paths = Vec::new();
        fn walk(b: &VgBuilder<'_>, c: usize, suffix: &[usize], out: &mut Vec<VgExitPath>) {
            let mut chain = Vec::with_capacity(1 + suffix.len());
            chain.push(c);
            chain.extend_from_slice(suffix);
            if c == 0 {
                out.push(VgExitPath {
                    origin: None,
                    chain,
                });
                return;
            }
            for &p in &b.block_preds[c] {
                if b.loop_of[p].is_none()
                    && b.func.blocks[p].term.kind == TermKind::Branch
                    && b.block_preds[c].len() == 1
                {
                    walk(b, p, &chain, out);
                } else {
                    out.push(VgExitPath {
                        origin: Some(p),
                        chain: chain.clone(),
                    });
                }
            }
        }
        walk(self, x, &[], &mut paths);
        paths
    }

    fn evaluate_path(&mut self, path: &VgExitPath, cur: &mut DetHashMap<i32, VgNodeId>) {
        for &bi in &path.chain {
            self.evaluate_insts(bi, cur, Some(path));
        }
    }

    fn read_path_reg(
        &mut self,
        path: &VgExitPath,
        cur: &mut DetHashMap<i32, VgNodeId>,
        reg: i32,
    ) -> VgNodeId {
        self.read_cur(path.chain[0], cur, Some(path), reg)
    }

    fn process(&mut self, bi: usize) {
        match self.block_state[bi] {
            2 => return,
            1 => {
                self.failed = true;
                return;
            }
            _ => {}
        }
        self.block_state[bi] = 1;
        let mut cur = det_map();
        self.evaluate_insts(bi, &mut cur, None);
        self.block_defs[bi] = cur;
        self.block_state[bi] = 2;
        if self.g.len() > self.budget {
            self.failed = true;
        }
    }

    fn read_end(&mut self, reg: i32, p: usize) -> VgNodeId {
        self.process(p);
        if self.failed {
            return self.konst(0);
        }
        if let Some(&v) = self.block_defs[p].get(&reg) {
            return v;
        }
        let v = self.read_start(reg, p);
        self.block_defs[p].insert(reg, v);
        v
    }

    fn value_at_end(&mut self, v: Value, p: usize) -> VgNodeId {
        match v {
            Value::Imm(c) => self.konst(c),
            Value::VReg(id) => self.read_end(id as i32, p),
            Value::StackSlot(off) => {
                let m = self.read_end(VG_MEMORY_REG, p);
                let o = self.konst(off as u64);
                self.op(VgOp::SlotLoad, &[m, o])
            }
            Value::None => self.konst(0),
        }
    }

    fn read_start(&mut self, reg: i32, bi: usize) -> VgNodeId {
        let carried = self
            .header(bi)
            .is_some_and(|li| self.loop_defs[li].contains_key(&reg));
        if let Some(li) = self.header(bi) {
            let entries = self.loop_entries[li].clone();
            let parent = self.loop_parent[li];
            let incoming = VgIncoming::Reg(reg);
            let init = if bi == 0 || entries.is_empty() {
                self.start(reg)
            } else {
                self.join(bi, &entries, parent, &incoming)
            };
            if !carried {
                return init;
            }
            let depth = self.loop_depth[li] as u64;
            let mu = self
                .g
                .placeholder(VgOp::Mu, depth, world_text(vg_sort_of(reg) != VgSort::Value));
            self.patches.push(VgMuPatch {
                mu,
                init,
                loop_idx: li,
                incoming,
            });
            return mu;
        }
        let preds = self.block_preds[bi].clone();
        if preds.is_empty() {
            return self.start(reg);
        }
        let incoming = VgIncoming::Reg(reg);
        self.join(bi, &preds, self.loop_of[bi], &incoming)
    }

    fn forwards(&self, p: usize, ctx: Option<usize>) -> bool {
        let blk = &self.func.blocks[p];
        p != 0
            && blk.insts.is_empty()
            && blk.term.kind == TermKind::Branch
            && self.loop_of[p] == ctx
            && self.header(p).is_none()
            && !self.block_preds[p].is_empty()
    }

    fn edges(&self, bi: usize, preds: &[usize], ctx: Option<usize>) -> Vec<VgEdge> {
        let mut out = Vec::with_capacity(preds.len());
        fn walk(
            b: &VgBuilder<'_>,
            p: usize,
            via: usize,
            pred_at_join: usize,
            ctx: Option<usize>,
            out: &mut Vec<VgEdge>,
        ) {
            if !b.forwards(p, ctx) {
                out.push(VgEdge {
                    from: p,
                    via,
                    pred_at_join,
                });
                return;
            }
            for &q in &b.block_preds[p] {
                walk(b, q, p, pred_at_join, ctx, out);
            }
        }
        for &p in preds {
            walk(self, p, bi, p, ctx, &mut out);
        }
        out.sort_by(|x, y| {
            self.func.blocks[x.from]
                .label
                .cmp(&self.func.blocks[y.from].label)
                .then(self.side(*x).cmp(&self.side(*y)))
        });
        out
    }

    fn side(&self, e: VgEdge) -> u8 {
        let t = &self.func.blocks[e.from].term;
        if t.kind == TermKind::If && self.cfg.index.get(&t.then_label).copied() != Some(e.via) {
            1
        } else {
            0
        }
    }

    fn read_incoming(&mut self, incoming: &VgIncoming, e: VgEdge) -> VgNodeId {
        match incoming {
            VgIncoming::Reg(reg) => self.read_end(*reg, e.from),
            VgIncoming::Phi(map) => {
                let v = map
                    .get(&e.pred_at_join)
                    .or_else(|| map.get(&e.from))
                    .copied()
                    .unwrap_or(Value::Imm(0));
                self.value_at_end(v, e.from)
            }
        }
    }

    fn join(
        &mut self,
        bi: usize,
        preds: &[usize],
        ctx: Option<usize>,
        incoming: &VgIncoming,
    ) -> VgNodeId {
        let reg = match incoming {
            VgIncoming::Reg(r) => *r,
            VgIncoming::Phi(_) => VG_PHI_REG,
        };
        let sort = vg_sort_of(reg);
        let world = sort != VgSort::Value;
        let edges = self.edges(bi, preds, ctx);
        if edges.len() == 1 {
            let e = edges[0];
            let v = self.read_incoming(incoming, e);
            return self.lift(v, self.loop_of[e.from], ctx, sort);
        }
        let mut arms: Vec<(VgNodeId, VgNodeId, u64)> = Vec::with_capacity(edges.len());
        for &e in &edges {
            let ec = self.edge_cond(e.from, e.via);
            let c = self.lift_cond(ec, self.loop_of[e.from], ctx);
            let ev = self.read_incoming(incoming, e);
            let val = self.lift(ev, self.loop_of[e.from], ctx, sort);
            let sh = self.shape(c);
            arms.push((c, val, sh));
        }
        if arms.iter().any(|a| self.is_zero(a.0)) && !arms.iter().all(|a| self.is_zero(a.0)) {
            arms.retain(|a| !self.is_zero(a.0));
        }
        if arms.len() == 1 {
            return arms[0].1;
        }
        if arms.len() == 2 {
            if let Some((a, _)) = self.branch_of(arms[0].0, arms[1].0) {
                return self.gamma(a, arms[0].1, arms[1].1, world);
            }
            if let Some((a, _)) = self.branch_of(arms[1].0, arms[0].0) {
                return self.gamma(a, arms[1].1, arms[0].1, world);
            }
        }
        arms.sort_by_key(|a| a.2);
        let mut r = arms.last().unwrap().1;
        for &(c, val, _) in arms[..arms.len() - 1].iter().rev() {
            r = self.gamma(c, val, r, world);
        }
        r
    }

    fn branch_of(&self, c1: VgNodeId, c2: VgNodeId) -> Option<(VgNodeId, Option<VgNodeId>)> {
        let split = |c: VgNodeId| -> [(Option<VgNodeId>, VgNodeId); 2] {
            let n = self.g.node(c);
            if n.op == VgOp::And && n.kids.len() == 2 {
                [(Some(n.kids[0]), n.kids[1]), (Some(n.kids[1]), n.kids[0])]
            } else {
                [(None, c), (None, c)]
            }
        };
        for x in split(c1) {
            for y in split(c2) {
                if x.0 == y.0 && self.negation(x.1, y.1) {
                    return Some((x.1, x.0));
                }
            }
        }
        None
    }

    fn negation(&self, x: VgNodeId, y: VgNodeId) -> bool {
        let is_not = |n: VgNodeId, of: VgNodeId| -> bool {
            let nd = self.g.node(n);
            nd.op == VgOp::Xor && nd.kids.len() == 2 && nd.kids[0] == of && self.is_one(nd.kids[1])
        };
        is_not(x, y) || is_not(y, x)
    }

    fn any_of(&mut self, mut conds: Vec<VgNodeId>) -> VgNodeId {
        conds.retain(|&c| !self.is_zero(c));
        if conds.is_empty() {
            return self.konst(0);
        }
        loop {
            let mut joined = false;
            'outer: for i in 0..conds.len() {
                for j in (i + 1)..conds.len() {
                    if let Some((_, guard)) = self.branch_of(conds[i], conds[j]) {
                        conds[i] = guard.unwrap_or_else(|| self.konst(1));
                        conds.remove(j);
                        joined = true;
                        break 'outer;
                    }
                }
            }
            if !joined || conds.len() <= 1 {
                break;
            }
        }
        if conds.len() > 1 {
            let mut pairs: Vec<(u64, VgNodeId)> =
                conds.into_iter().map(|c| (self.shape(c), c)).collect();
            pairs.sort_by_key(|p| p.0);
            conds = pairs.into_iter().map(|p| p.1).collect();
        }
        let mut r = conds[0];
        for &c in &conds[1..] {
            r = self.op(VgOp::Or, &[r, c]);
        }
        r
    }

    fn shape(&mut self, x: VgNodeId) -> u64 {
        let xi = x.index();
        if xi < self.shapes.len() && self.shapes[xi] != 0 {
            return self.shapes[xi];
        }
        let (op, imm, text, kids_len, all_kids) = {
            let n = self.g.node(x);
            if n.op == VgOp::World0
                || (n.op == VgOp::Proj && n.imm == 1)
                || n.op == VgOp::SlotStore
                || n.is_world()
            {
                return VG_WORLD_SHAPE;
            }
            (n.op, n.imm, n.text, n.kids.len(), n.kids.clone())
        };
        let mut h = 14695981039346656037u64;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(1099511628211);
        };
        for &b in op.as_str().as_bytes() {
            mix(&mut h, b as u64);
        }
        mix(&mut h, imm);
        if let Some(t) = text {
            for &b in resolve_sym(t).as_bytes() {
                mix(&mut h, b as u64);
            }
        }
        if op != VgOp::Mu {
            let pair = commuted_pair(op, kids_len);
            let mut i = 0;
            while i < kids_len {
                if pair == Some(i) {
                    let s = self.shape(all_kids[i]);
                    let t = self.shape(all_kids[i + 1]);
                    mix(&mut h, s.min(t));
                    mix(&mut h, s.max(t));
                    i += 2;
                } else {
                    let s = self.shape(all_kids[i]);
                    mix(&mut h, s);
                    i += 1;
                }
            }
        }
        h |= 1;
        if xi >= self.shapes.len() {
            self.shapes.resize(self.g.len(), 0);
        }
        self.shapes[xi] = h;
        h
    }

    fn lift(
        &mut self,
        mut v: VgNodeId,
        from: Option<usize>,
        to: Option<usize>,
        sort: VgSort,
    ) -> VgNodeId {
        let mut cur = from;
        while cur != to {
            let Some(li) = cur else {
                self.failed = true;
                return v;
            };
            v = self.eta(li, v, sort);
            cur = self.loop_parent[li];
        }
        v
    }

    fn eta(&mut self, li: usize, v: VgNodeId, sort: VgSort) -> VgNodeId {
        let d = self.loop_depth[li] as u64;
        if sort != VgSort::World && !self.variant(d, v) {
            return v;
        }
        let ex = self.exit_any(li);
        self.g
            .add_node(VgOp::Eta, d, world_text(sort != VgSort::Value), &[ex, v])
    }

    fn variant(&mut self, d: u64, x: VgNodeId) -> bool {
        let mut memo = self.variance.remove(&d).unwrap_or_default();
        fn walk(g: &Graph, d: u64, x: VgNodeId, memo: &mut Vec<u8>) -> bool {
            let xi = x.index();
            if xi < memo.len() && memo[xi] != 0 {
                return memo[xi] == 2;
            }
            let n = g.node(x);
            let v = match n.op {
                VgOp::Mu => n.imm >= d,
                VgOp::Eta if n.imm == d => false,
                _ => {
                    let mut found = false;
                    for &k in &n.kids {
                        if walk(g, d, k, memo) {
                            found = true;
                            break;
                        }
                    }
                    found
                }
            };
            if xi >= memo.len() {
                memo.resize(g.len(), 0);
            }
            memo[xi] = if v { 2 } else { 1 };
            v
        }
        let res = walk(self.g, d, x, &mut memo);
        self.variance.insert(d, memo);
        res
    }

    fn lift_cond(&mut self, mut c: VgNodeId, from: Option<usize>, to: Option<usize>) -> VgNodeId {
        let mut cur = from;
        while cur != to {
            let Some(li) = cur else {
                self.failed = true;
                return c;
            };
            let ent = self.entry(li);
            let eta_c = self.eta(li, c, VgSort::Value);
            c = self.and(ent, eta_c);
            cur = self.loop_parent[li];
        }
        c
    }

    fn edge_cond(&mut self, p: usize, t: usize) -> VgNodeId {
        let term = &self.func.blocks[p].term;
        if term.kind != TermKind::If || term.then_label == term.else_label {
            return self.reach(p);
        }
        let side = if self.cfg.index.get(&term.then_label).copied() == Some(t) {
            0
        } else {
            1
        };
        if let Some(c) = self.block_edge[p][side] {
            return c;
        }
        let r = self.reach(p);
        let a = self.value_at_end(term.a, p);
        let b = if term.cmp == Cond::NZ {
            self.konst(0)
        } else {
            self.value_at_end(term.b, p)
        };
        let mut c = self.compare(term.cmp, a, b);
        if side == 1 {
            c = self.not(c);
        }
        let v = self.and(r, c);
        if !self.failed {
            self.block_edge[p][side] = Some(v);
        }
        v
    }

    fn reach(&mut self, bi: usize) -> VgNodeId {
        if bi == 0 || self.header(bi).is_some() {
            return self.konst(1);
        }
        if let Some(r) = self.block_reach[bi] {
            return r;
        }
        let ctx = self.loop_of[bi];
        let preds = self.block_preds[bi].clone();
        let edges = self.edges(bi, &preds, ctx);
        let mut conds = Vec::with_capacity(edges.len());
        for e in edges {
            let ec = self.edge_cond(e.from, e.via);
            conds.push(self.lift_cond(ec, self.loop_of[e.from], ctx));
        }
        let r = self.any_of(conds);
        self.block_reach[bi] = Some(r);
        r
    }

    fn entry(&mut self, li: usize) -> VgNodeId {
        if let Some(e) = self.loop_entry_cond[li] {
            return e;
        }
        let header = self.cfg.loops[li].header;
        let parent = self.loop_parent[li];
        let mut conds = Vec::new();
        if header == 0 {
            conds.push(self.konst(1));
        }
        let entries = self.loop_entries[li].clone();
        for e in self.edges(header, &entries, parent) {
            let ec = self.edge_cond(e.from, e.via);
            conds.push(self.lift_cond(ec, self.loop_of[e.from], parent));
        }
        let e = self.any_of(conds);
        self.loop_entry_cond[li] = Some(e);
        e
    }

    fn exit_any(&mut self, li: usize) -> VgNodeId {
        if let Some(e) = self.loop_exit_cond[li] {
            return e;
        }
        if self.loop_exit_visiting[li] {
            self.failed = true;
            return self.konst(0);
        }
        self.loop_exit_visiting[li] = true;
        let by_label = self.by_label.clone();
        let mut conds = Vec::new();
        for x in by_label {
            if !self.cfg.loops[li].block_set.contains(&x) || self.failed {
                continue;
            }
            let term = &self.func.blocks[x].term;
            if matches!(term.kind, TermKind::Return | TermKind::Exit) {
                let r = self.reach(x);
                conds.push(self.lift_cond(r, self.loop_of[x], Some(li)));
                continue;
            }
            for &t in &self.cfg.succ[x] {
                if !self.cfg.loops[li].block_set.contains(&t) {
                    let ec = self.edge_cond(x, t);
                    conds.push(self.lift_cond(ec, self.loop_of[x], Some(li)));
                }
            }
        }
        let e = self.any_of(conds);
        self.loop_exit_visiting[li] = false;
        self.loop_exit_cond[li] = Some(e);
        e
    }

    fn normalize_exit_value(&mut self, t: &Term, val: VgNodeId) -> (VgNodeId, VgNodeId) {
        let kind_n = if t.kind == TermKind::Return {
            self.konst(0)
        } else {
            self.konst(1)
        };
        (kind_n, val)
    }
}

/// Encodes any reducible MIR `Function` (acyclic or with arbitrary nested
/// natural loops, SSA `Phi`s or post-SSA mutable VRegs, and optional
/// `CallSummaries`) into a gated-SSA `hi_vg::Graph`, returning the `Outcome`
/// root node ID when supported.
pub fn value_graph(
    g: &mut Graph,
    func: &Function,
    calls: Option<&CallSummaries>,
) -> Option<VgNodeId> {
    if func.blocks.is_empty() {
        return None;
    }
    let normalized = tail_calls_as_loops(phis_simplified(func));
    build_value_graph(g, &normalized, calls, VG_DEFAULT_BUDGET)
}

fn build_value_graph(
    g: &mut Graph,
    func: &Function,
    calls: Option<&CallSummaries>,
    budget: usize,
) -> Option<VgNodeId> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = CfgInfo::analyze(func);
    // Reject irreducible CFGs.
    for &p in &cfg.rpo {
        for &h in &cfg.succ[p] {
            if cfg.order[h] <= cfg.order[p] && !cfg.dominates(h, p) {
                return None;
            }
        }
    }

    let n = func.blocks.len();
    let nl = cfg.loops.len();

    let mut loop_of: Vec<Option<usize>> = vec![None; n];
    for (bi, slot) in loop_of.iter_mut().enumerate() {
        *slot = cfg
            .loops
            .iter()
            .enumerate()
            .filter(|(_, lp)| lp.block_set.contains(&bi))
            .min_by_key(|(_, lp)| lp.blocks.len())
            .map(|(li, _)| li);
    }
    let mut loop_parent: Vec<Option<usize>> = vec![None; nl];
    for (li, lp) in cfg.loops.iter().enumerate() {
        loop_parent[li] = cfg
            .loops
            .iter()
            .enumerate()
            .filter(|&(oi, olp)| {
                oi != li
                    && olp.block_set.contains(&lp.header)
                    && olp.blocks.len() >= lp.blocks.len()
                    && (olp.blocks.len() > lp.blocks.len() || oi < li)
            })
            .min_by_key(|(_, olp)| olp.blocks.len())
            .map(|(oi, _)| oi);
    }
    let mut loop_depth: Vec<u32> = vec![1; nl];
    for li in 0..nl {
        let mut d = 1u32;
        let mut cur = loop_parent[li];
        let mut guard = 0;
        while let Some(p) = cur {
            d += 1;
            cur = loop_parent[p];
            guard += 1;
            if guard > nl {
                return None;
            }
        }
        loop_depth[li] = d;
    }

    let mut by_label = cfg.rpo.clone();
    by_label.sort_by(|&a, &b| func.blocks[a].label.cmp(&func.blocks[b].label));

    let mut block_preds = vec![Vec::new(); n];
    for &bi in &cfg.rpo {
        let mut ps: Vec<usize> = cfg.pred[bi]
            .iter()
            .copied()
            .filter(|&p| cfg.is_reachable(p))
            .collect();
        ps.sort_by(|&a, &b| func.blocks[a].label.cmp(&func.blocks[b].label));
        ps.dedup();
        block_preds[bi] = ps;
    }

    let mut loop_entries = vec![Vec::new(); nl];
    for (li, lp) in cfg.loops.iter().enumerate() {
        for &p in &block_preds[lp.header] {
            if !lp.block_set.contains(&p) {
                loop_entries[li].push(p);
            }
        }
    }

    let mut b = VgBuilder {
        g,
        func,
        cfg: &cfg,
        calls,
        budget,
        by_label,
        block_preds,
        block_state: vec![0; n],
        block_defs: (0..n).map(|_| det_map()).collect(),
        block_reach: vec![None; n],
        block_edge: vec![[None, None]; n],
        loop_of,
        loop_parent,
        loop_depth,
        loop_entries,
        loop_defs: (0..nl).map(|_| det_map()).collect(),
        loop_entry_cond: vec![None; nl],
        loop_exit_cond: vec![None; nl],
        loop_exit_visiting: vec![false; nl],
        patches: Vec::new(),
        world0: None,
        none_node: None,
        known: det_map(),
        shapes: Vec::new(),
        variance: det_map(),
        failed: false,
    };

    b.index_loop_definitions();

    struct ExitEvent {
        key: String,
        cond: VgNodeId,
        kind: VgNodeId,
        value: VgNodeId,
        world: VgNodeId,
    }

    let mut events: Vec<ExitEvent> = Vec::new();
    let by_label = b.by_label.clone();
    for bi in by_label {
        let t = &func.blocks[bi].term;
        if !matches!(t.kind, TermKind::Return | TermKind::Exit) {
            continue;
        }
        if b.loop_of[bi].is_none() {
            for path in b.exit_paths(bi) {
                let mut cur = det_map();
                b.evaluate_path(&path, &mut cur);
                let mem = b.read_path_reg(&path, &mut cur, VG_MEMORY_REG);
                let val = match t.value {
                    Value::Imm(v) => b.konst(v),
                    Value::VReg(id) => b.read_path_reg(&path, &mut cur, id as i32),
                    Value::StackSlot(off) => {
                        let o = b.konst(off as u64);
                        b.op(VgOp::SlotLoad, &[mem, o])
                    }
                    Value::None => b.konst(0),
                };
                let world = b.read_path_reg(&path, &mut cur, VG_WORLD_REG);
                let (key, cond) = if let Some(orig) = path.origin {
                    let k = format!(
                        "{}\x00{}",
                        func.blocks[orig].label, func.blocks[path.chain[0]].label
                    );
                    let ec = b.edge_cond(orig, path.chain[0]);
                    let c = b.lift_cond(ec, b.loop_of[orig], None);
                    (k, c)
                } else {
                    (func.blocks[path.chain[0]].label.clone(), b.konst(1))
                };
                let (kind_n, val_n) = b.normalize_exit_value(t, val);
                events.push(ExitEvent {
                    key,
                    cond,
                    kind: kind_n,
                    value: val_n,
                    world,
                });
            }
        } else {
            let reach = b.reach(bi);
            let from = b.loop_of[bi];
            let val = b.value_at_end(t.value, bi);
            let world = b.read_end(VG_WORLD_REG, bi);
            let (kind_n, val_n) = b.normalize_exit_value(t, val);
            events.push(ExitEvent {
                key: func.blocks[bi].label.clone(),
                cond: b.lift_cond(reach, from, None),
                kind: kind_n,
                value: b.lift(val_n, from, None, VgSort::Value),
                world: b.lift(world, from, None, VgSort::World),
            });
        }
    }

    events.retain(|e| !b.is_zero(e.cond));

    let mut keyed: Vec<(u64, u64, u64, u64, ExitEvent)> = events
        .into_iter()
        .map(|e| {
            let s0 = b.shape(e.cond);
            let s1 = b.shape(e.kind);
            let s2 = b.shape(e.value);
            let s3 = b.shape(e.world);
            (s0, s1, s2, s3, e)
        })
        .collect();
    keyed.sort_by(|x, y| {
        x.0.cmp(&y.0)
            .then(x.1.cmp(&y.1))
            .then(x.2.cmp(&y.2))
            .then(x.3.cmp(&y.3))
            .then(x.4.key.cmp(&y.4.key))
    });
    let events: Vec<ExitEvent> = keyed.into_iter().map(|t| t.4).collect();

    let mut p_idx = 0;
    while p_idx < b.patches.len() && !b.failed {
        let p = b.patches[p_idx].clone();
        p_idx += 1;
        let lp = &b.cfg.loops[p.loop_idx];
        let mut latches = lp.latches.clone();
        latches.sort_by(|&x, &y| b.func.blocks[x].label.cmp(&b.func.blocks[y].label));
        let next = b.join(lp.header, &latches, Some(p.loop_idx), &p.incoming);
        b.g.patch(p.mu, [p.init, next].as_slice());
    }

    if b.failed || events.is_empty() || b.g.len() > budget {
        return None;
    }

    let (kind, value, world) = if events.len() == 1 {
        (events[0].kind, events[0].value, events[0].world)
    } else {
        let mut ks = Vec::with_capacity(2 * events.len());
        let mut vs = Vec::with_capacity(2 * events.len());
        let mut ws = Vec::with_capacity(2 * events.len());
        for e in &events {
            ks.push(e.cond);
            ks.push(e.kind);
            vs.push(e.cond);
            vs.push(e.value);
            ws.push(e.cond);
            ws.push(e.world);
        }
        let k = b.g.add_node(VgOp::Choice, 0, None, &ks);
        let v = b.g.add_node(VgOp::Choice, 0, None, &vs);
        let w = b.g.add_node(VgOp::Choice, 0, world_text(true), &ws);
        (k, v, w)
    };
    let root = b.g.add_node(VgOp::Outcome, 0, None, &[kind, value, world]);
    (b.g.len() <= budget).then_some(root)
}

fn call_summaries_key(bh: Hash, calls: Option<&CallSummaries>) -> Hash {
    let Some(cs) = calls else {
        return bh;
    };
    if cs.is_empty() {
        return bh;
    }
    let mut buf = Vec::with_capacity(32 + cs.len() * 16);
    buf.extend_from_slice(bh.as_bytes());
    for (name, sum) in cs {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.push(sum.to_bits());
    }
    Hash::bytes(&buf)
}

/// Proves two MIR functions equivalent via `hi_vg::prove`, returning a serialized
/// `"value-graph"` [`RuleClaim`] verified by `hi_cert::check_claim("value-graph", ...)`.
pub fn prove_value_graph(
    before: &Function,
    after: &Function,
    calls: Option<&CallSummaries>,
    budget: usize,
) -> Option<RuleClaim> {
    if before.signature() != after.signature() {
        return None;
    }
    let bh = before.hash();
    let ah = after.hash();
    let key = (call_summaries_key(bh, calls), ah);
    if let Some(entry) = VG_PROOF_CACHE.get(&key) {
        return entry
            .value()
            .as_ref()
            .map(|p| RuleClaim::new(REL_VALUE_GRAPH, p.clone()));
    }

    let mut g = Graph::with_capacity(256);
    let na_fn = tail_calls_as_loops(phis_simplified(before));
    let nb_fn = tail_calls_as_loops(phis_simplified(after));
    let ra = build_value_graph(&mut g, &na_fn, calls, budget);
    let rb = ra.and_then(|_| build_value_graph(&mut g, &nb_fn, calls, budget));
    let payload = match (ra, rb) {
        (Some(a), Some(b)) => {
            let (reached, roots) = g.reachable(&[a, b]);
            let (na, nb) = (roots[0], roots[1]);
            let eff_budget = if reached.len() > 256 {
                budget.min(16_384)
            } else {
                budget
            };
            if hi_vg::prove(&reached, na, nb, eff_budget) {
                Some(encode_proof(&reached, na, nb))
            } else {
                None
            }
        }
        _ => None,
    };
    VG_PROOF_CACHE.insert(key, payload.clone());
    payload.map(|p| RuleClaim::new(REL_VALUE_GRAPH, p))
}

// ---------------------------------------------------------------------------
// LIR Module Validation (`validate_module`, Rayon-parallel)
// ---------------------------------------------------------------------------

/// Result of [`validate_module`].
#[derive(Debug, Clone)]
pub struct ValidationReport {
    pub checks: usize,
    pub hash: Hash,
    pub records: Vec<PassValidation>,
}

/// Validates all LIR invariants across every function in `m` in parallel via Rayon:
/// operand shapes, register-file membership, 8-byte spill-slot alignment, call
/// targets/arities, block reachability, assigned-before-read dataflow, and TAL
/// LIR register typing.
pub fn validate_module(m: &Module) -> Result<ValidationReport, MirError> {
    let rf = reg_file_of(m);
    let mut by_name: DetHashMap<&str, usize> = det_map();
    for (i, f) in m.functions.iter().enumerate() {
        by_name.insert(f.name.as_str(), i);
    }
    if !m.entry.is_empty() && !by_name.contains_key(m.entry.as_str()) {
        return Err(MirError::msg(format!(
            "backend: validate: entry {:?} is missing",
            m.entry
        )));
    }
    if m.entry.is_empty() && m.exports.is_empty() && m.functions.is_empty() {
        return Err(MirError::msg("backend: validate: empty module"));
    }

    let per_fn: Vec<Result<(usize, Hash, Hash, PassValidation), MirError>> = m
        .functions
        .par_iter()
        .map(|func| validate_one_lir_fn(m, func, rf, &by_name))
        .collect();

    let mut total_checks = 0usize;
    let mut records = Vec::with_capacity(m.functions.len());
    let mut hash_input = Vec::with_capacity(m.functions.len() * 64);

    for res in per_fn {
        let (checks, fn_hash, proof_hash, rec) = res?;
        total_checks += checks;
        hash_input.extend_from_slice(fn_hash.as_bytes());
        hash_input.extend_from_slice(proof_hash.as_bytes());
        records.push(rec);
    }

    Ok(ValidationReport {
        checks: total_checks,
        hash: Hash::bytes(&hash_input),
        records,
    })
}

fn validate_one_lir_fn(
    m: &Module,
    func: &Function,
    rf: &RegFile,
    by_name: &DetHashMap<&str, usize>,
) -> Result<(usize, Hash, Hash, PassValidation), MirError> {
    let fail = |blk: &str, msg: String| MirError::Validate {
        func: func.name.clone(),
        block: blk.to_owned(),
        msg,
    };
    if func.blocks.is_empty() {
        return Err(fail("", "function has no blocks".into()));
    }
    if !func.facts.effects.is_empty()
        || func.facts.open_row
        || !func.facts.evidence_slots.is_empty()
    {
        return Err(fail("", "effect row survives lowering".into()));
    }
    verify_calls(m, func, by_name)?;

    let mut labels = hi_base::det_set();
    for b in &func.blocks {
        if !labels.insert(b.label.as_str()) {
            return Err(fail(&b.label, "duplicate block label".into()));
        }
    }

    let mut checks = 0usize;
    let allowed = rf.avail | rf.fp_avail;
    let check_val = |blk: &str, v: Value, checks: &mut usize| -> Result<(), MirError> {
        *checks += 1;
        match v {
            Value::VReg(id) => {
                if id >= 64 || (allowed & (1u64 << id)) == 0 {
                    return Err(fail(blk, format!("register {id} outside the register file")));
                }
            }
            Value::StackSlot(off) => {
                if !off.is_multiple_of(8) {
                    return Err(fail(blk, format!("invalid stack slot {off}")));
                }
            }
            Value::None | Value::Imm(_) => {}
        }
        Ok(())
    };

    let sigs = m.signatures();
    // Enforce GPR vs FP register class legality: FP registers (`rf.fp_avail`)
    // may ONLY appear in float operands/results or polymorphic word moves/loads/stores;
    // every integer/address/branch/indirect-call-target operand MUST be a GPR!
    let check_reg_class = |blk: &str, v: Value, allow_fp: bool| -> Result<(), MirError> {
        if rf.fp_avail == 0 || allow_fp {
            return Ok(());
        }
        if let Value::VReg(id) = v
            && (rf.fp_avail & (1u64 << id)) != 0
        {
            return Err(fail(
                blk,
                format!("integer/address operand r{id} is in an FP register"),
            ));
        }
        Ok(())
    };

    for (bi, b) in func.blocks.iter().enumerate() {
        let mut params_head = bi == 0;
        for inst in &b.insts {
            if inst.op == Opcode::Phi {
                return Err(fail(&b.label, "phi after SSA destruction".into()));
            }
            if inst.op == Opcode::LoadParam {
                if !params_head {
                    return Err(fail(
                        &b.label,
                        "parameter load outside the entry head".into(),
                    ));
                }
            } else {
                params_head = false;
            }
            check_inst(inst, true).map_err(|e| fail(&b.label, e.to_string()))?;
            check_val(&b.label, inst.dst, &mut checks)?;
            let mut err = None;
            for_each_use(inst, |v| {
                if err.is_none()
                    && let Err(e) = check_val(&b.label, v, &mut checks)
                {
                    err = Some(e);
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            // Enforce GPR vs FP register class legality.
            if rf.fp_avail != 0 {
                match inst.op {
                    Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv => {
                        check_reg_class(&b.label, inst.dst, true)?;
                        check_reg_class(&b.label, inst.a, true)?;
                        check_reg_class(&b.label, inst.b, true)?;
                    }
                    Opcode::FSqrt => {
                        check_reg_class(&b.label, inst.dst, true)?;
                        check_reg_class(&b.label, inst.a, true)?;
                    }
                    Opcode::FEq | Opcode::FNe | Opcode::FLt | Opcode::FLe => {
                        check_reg_class(&b.label, inst.dst, false)?;
                        check_reg_class(&b.label, inst.a, true)?;
                        check_reg_class(&b.label, inst.b, true)?;
                    }
                    Opcode::IntToFloat => {
                        check_reg_class(&b.label, inst.dst, true)?;
                        check_reg_class(&b.label, inst.a, false)?;
                    }
                    Opcode::FloatToInt => {
                        check_reg_class(&b.label, inst.dst, false)?;
                        check_reg_class(&b.label, inst.a, true)?;
                    }
                    Opcode::LoadParam => {
                        let idx = inst.b.as_imm().unwrap_or(0);
                        check_reg_class(
                            &b.label,
                            inst.dst,
                            func.param_class(idx) == crate::types::Class::Float,
                        )?;
                    }
                    Opcode::Call | Opcode::CallIndirect => {
                        let sig = if inst.op == Opcode::Call {
                            sigs.get(&inst.target).cloned()
                        } else {
                            crate::types::Signature::parse_sig_text(&inst.target).ok()
                        };
                        if inst.op == Opcode::CallIndirect {
                            check_reg_class(&b.label, inst.a, false)?;
                        }
                        if let Some(s) = sig {
                            check_reg_class(
                                &b.label,
                                inst.dst,
                                s.result == crate::types::Class::Float,
                            )?;
                            for (ai, &arg) in inst.args.iter().enumerate() {
                                let want_fp = s
                                    .params
                                    .get(ai)
                                    .is_some_and(|&c| c == crate::types::Class::Float);
                                check_reg_class(&b.label, arg, want_fp)?;
                            }
                        }
                    }
                    Opcode::Mov => {
                        // Polymorphic register move (either class allowed).
                    }
                    Opcode::Load => {
                        check_reg_class(&b.label, inst.a, false)?;
                        check_reg_class(&b.label, inst.b, false)?;
                    }
                    Opcode::Store => {
                        check_reg_class(&b.label, inst.a, false)?;
                        check_reg_class(&b.label, inst.b, false)?;
                    }
                    _ => {
                        check_reg_class(&b.label, inst.dst, false)?;
                        let mut cerr = None;
                        for_each_use(inst, |v| {
                            if cerr.is_none()
                                && let Err(e) = check_reg_class(&b.label, v, false)
                            {
                                cerr = Some(e);
                            }
                        });
                        if let Some(e) = cerr {
                            return Err(e);
                        }
                    }
                }
            }
        }
        check_term(&b.term, true).map_err(|e| fail(&b.label, e.to_string()))?;
        for s in b.term.successors() {
            if !labels.contains(s) {
                return Err(fail(&b.label, format!("unresolved branch target {s:?}")));
            }
        }
        if b.term.kind == TermKind::If && b.term.then_label == b.term.else_label {
            return Err(fail(
                &b.label,
                "conditional branch with equal targets".into(),
            ));
        }
        let mut err = None;
        for_each_term_use(&b.term, |v| {
            if err.is_none()
                && let Err(e) = check_val(&b.label, v, &mut checks)
            {
                err = Some(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        if rf.fp_avail != 0 {
            if b.term.kind == TermKind::Return {
                check_reg_class(
                    &b.label,
                    b.term.value,
                    func.result == crate::types::Class::Float,
                )?;
            } else {
                let mut cerr = None;
                for_each_term_use(&b.term, |v| {
                    if cerr.is_none()
                        && let Err(e) = check_reg_class(&b.label, v, false)
                    {
                        cerr = Some(e);
                    }
                });
                if let Some(e) = cerr {
                    return Err(e);
                }
            }
        }
    }

    // C23: Reject hidden tail calls whose result reaches a return only through jumps/copies
    // without ending the block as `call ...; return dst`.
    check_hidden_tail_call(func)?;

    let cfg = CfgInfo::reachable(func);
    for (bi, b) in func.blocks.iter().enumerate() {
        if !cfg.is_reachable(bi) {
            return Err(fail(&b.label, "unreachable block".into()));
        }
    }
    let acyclic = cfg.is_acyclic();
    check_assigned(func, rf, &cfg, acyclic)?;
    let proof_bytes = check_lir_types(func, rf, &cfg, acyclic)?;
    let fn_hash = func.hash();
    let proof_hash = Hash::bytes(&proof_bytes);
    let mut rec = PassValidation::new(STAGE_LIR, &func.name, fn_hash, fn_hash);
    rec.add_claim(REL_CHECKED, Some(proof_bytes));

    Ok((checks, fn_hash, proof_hash, rec))
}

/// C23: Reports any call in tail position whose result reaches a `Return`
/// solely through register moves and unconditional branches without ending its
/// block directly with `return dst`.
fn check_hidden_tail_call(func: &Function) -> Result<(), MirError> {
    let mut blk_idx: DetHashMap<&str, usize> = det_map();
    for (i, b) in func.blocks.iter().enumerate() {
        blk_idx.insert(b.label.as_str(), i);
    }
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ci, inst) in b.insts.iter().enumerate() {
            if !crate::ops::is_call(inst.op) || inst.dst.is_none() {
                continue;
            }
            if ci == b.insts.len() - 1 && b.term.kind == TermKind::Return {
                continue;
            }
            if tail_reaches_return(func, &blk_idx, bi, ci, inst.dst) {
                return Err(MirError::Validate {
                    func: func.name.clone(),
                    block: b.label.clone(),
                    msg: format!(
                        "the call of {} in tail position does not end its block with the return of its result",
                        inst.target
                    ),
                });
            }
        }
    }
    Ok(())
}

fn tail_reaches_return(
    func: &Function,
    blk_idx: &DetHashMap<&str, usize>,
    start_bi: usize,
    call_idx: usize,
    mut cur_val: Value,
) -> bool {
    let mut bi = start_bi;
    let mut ii = call_idx + 1;
    let mut visited = hi_base::det_set();
    loop {
        let b = &func.blocks[bi];
        for inst in &b.insts[ii..] {
            if inst.op == Opcode::Mov && inst.a == cur_val && !inst.dst.is_none() {
                cur_val = inst.dst;
            } else {
                return false;
            }
        }
        match b.term.kind {
            TermKind::Return => return b.term.value == cur_val,
            TermKind::Branch => {
                let Some(&next) = blk_idx.get(b.term.then_label.as_str()) else {
                    return false;
                };
                if !visited.insert(next) {
                    return false;
                }
                bi = next;
                ii = 0;
            }
            _ => return false,
        }
    }
}

/// Checks that every physical register read is preceded by a write on all CFG paths.
fn check_assigned(
    func: &Function,
    rf: &RegFile,
    cfg: &CfgInfo,
    acyclic: bool,
) -> Result<(), MirError> {
    let n = func.blocks.len();
    let mut out = vec![u64::MAX; n];
    let entry_mask = |bi: usize, out: &[u64]| -> u64 {
        if bi == 0 {
            return 0;
        }
        let mut mask = u64::MAX;
        for &p in &cfg.pred[bi] {
            mask &= out[p];
        }
        mask
    };

    if !acyclic {
        let mut keep_gen = vec![(u64::MAX, 0u64); n];
        for &bi in &cfg.rpo {
            let (mut keep, mut gen_mask) = (u64::MAX, 0u64);
            for inst in &func.blocks[bi].insts {
                let kill = clobber_mask(rf, inst);
                keep &= !kill;
                gen_mask &= !kill;
                if let Value::VReg(id) = inst.dst {
                    gen_mask |= 1u64 << id;
                }
            }
            keep_gen[bi] = (keep, gen_mask);
        }
        loop {
            let mut changed = false;
            for &bi in &cfg.rpo {
                let (keep, gen_mask) = keep_gen[bi];
                let o = (entry_mask(bi, &out) & keep) | gen_mask;
                if o != out[bi] {
                    out[bi] = o;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    for &bi in &cfg.rpo {
        let b = &func.blocks[bi];
        let mut mask = entry_mask(bi, &out);
        for inst in &b.insts {
            let mut bad = None;
            for_each_use(inst, |v| {
                if bad.is_none()
                    && let Value::VReg(id) = v
                    && (mask & (1u64 << id)) == 0
                {
                    bad = Some(id);
                }
            });
            if let Some(id) = bad {
                return Err(MirError::Validate {
                    func: func.name.clone(),
                    block: b.label.clone(),
                    msg: format!("r{id} read before it is written"),
                });
            }
            mask &= !clobber_mask(rf, inst);
            if let Value::VReg(id) = inst.dst {
                mask |= 1u64 << id;
            }
        }
        let mut bad = None;
        for_each_term_use(&b.term, |v| {
            if bad.is_none()
                && let Value::VReg(id) = v
                && (mask & (1u64 << id)) == 0
            {
                bad = Some(id);
            }
        });
        if let Some(id) = bad {
            return Err(MirError::Validate {
                func: func.name.clone(),
                block: b.label.clone(),
                msg: format!("r{id} read before it is written in terminator"),
            });
        }
        if acyclic {
            out[bi] = mask;
        }
    }
    Ok(())
}

/// Forward dataflow TAL LIR register type checking (Morrisett et al., TOPLAS 1999).
fn check_lir_types(
    func: &Function,
    rf: &RegFile,
    cfg: &CfgInfo,
    acyclic: bool,
) -> Result<Vec<u8>, MirError> {
    let n = func.blocks.len();
    let mut out = vec![[ValType::None; 64]; n];

    let transfer = |bi: usize, mut regs: [ValType; 64], check: bool| -> Result<[ValType; 64], MirError> {
        let b = &func.blocks[bi];
        for inst in &b.insts {
            let type_of = |v: Value| match v {
                Value::VReg(id) => regs[id as usize],
                Value::Imm(_) => ValType::Int,
                _ => ValType::Word,
            };
            if check
                && let Err(msg) = type_error(inst, type_of, |v| match v {
                    Value::VReg(id) => format!("r{id}"),
                    other => other.to_string(),
                })
            {
                return Err(MirError::Validate {
                    func: func.name.clone(),
                    block: b.label.clone(),
                    msg: format!("lir types: {msg}"),
                });
            }
            let t = result_type(inst, type_of);
            let mut clob = clobber_mask(rf, inst);
            while clob != 0 {
                let r = clob.trailing_zeros() as usize;
                regs[r] = ValType::None;
                clob &= clob - 1;
            }
            if let Value::VReg(id) = inst.dst {
                regs[id as usize] = t;
            }
        }
        Ok(regs)
    };

    let entry = |bi: usize, out: &[[ValType; 64]]| -> [ValType; 64] {
        let preds = &cfg.pred[bi];
        if preds.is_empty() {
            return [ValType::None; 64];
        }
        let mut regs = out[preds[0]];
        for &p in &preds[1..] {
            for k in 0..64 {
                regs[k] = regs[k].join(out[p][k]);
            }
        }
        regs
    };

    if !acyclic {
        loop {
            let mut changed = false;
            for &bi in &cfg.rpo {
                let regs = entry(bi, &out);
                let o = transfer(bi, regs, false)?;
                if o != out[bi] {
                    out[bi] = o;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut proof = Vec::with_capacity(32 * cfg.rpo.len());
    for &bi in &cfg.rpo {
        let regs = entry(bi, &out);
        let o = transfer(bi, regs, true)?;
        if acyclic {
            out[bi] = o;
        }
        proof.extend_from_slice(func.blocks[bi].label.as_bytes());
        proof.push(b':');
        for (k, &t) in regs.iter().enumerate() {
            if t != ValType::None {
                proof.extend_from_slice(format!(" r{k}:{}", t.as_str()).as_bytes());
            }
        }
        proof.push(b'\n');
    }
    Ok(proof)
}

// ---------------------------------------------------------------------------
// Remaining Claim Checkers & `claim_checkers()` Registry
// ---------------------------------------------------------------------------

/// Produces a `"block-order"` claim proving `after` is a block permutation of
/// `before` keeping the entry block first.
pub fn block_order_proof(before: &Function, after: &Function) -> Option<RuleClaim> {
    check_block_order(before, after).ok()?;
    let bt = format_function(before);
    let at = format_function(after);
    let mut payload = Vec::with_capacity(bt.len() + at.len() + 1);
    payload.extend_from_slice(bt.as_bytes());
    payload.push(0);
    payload.extend_from_slice(at.as_bytes());
    Some(RuleClaim::new(REL_BLOCK_ORDER, payload))
}

fn check_block_order(before: &Function, after: &Function) -> Result<(), CertError> {
    if format_header(before) != format_header(after) {
        return Err(CertError::External(
            "block-order claim: headers differ".into(),
        ));
    }
    if before.blocks.len() != after.blocks.len()
        || before.blocks.is_empty()
        || before.blocks[0].label != after.blocks[0].label
    {
        return Err(CertError::External(
            "block-order claim: not a permutation keeping entry block".into(),
        ));
    }
    let mut by_lbl: DetHashMap<&str, String> = det_map();
    for b in &before.blocks {
        if by_lbl.insert(b.label.as_str(), format_block(b)).is_some() {
            return Err(CertError::External(
                "block-order claim: duplicate block label".into(),
            ));
        }
    }
    for b in &after.blocks {
        let Some(want) = by_lbl.remove(b.label.as_str()) else {
            return Err(CertError::External(format!(
                "block-order claim: unexpected block {:?}",
                b.label
            )));
        };
        if want != format_block(b) {
            return Err(CertError::External(format!(
                "block-order claim: block {:?} differs",
                b.label
            )));
        }
    }
    Ok(())
}

pub fn check_block_order_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    let sep = payload
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| CertError::External("block-order claim: want two texts".into()))?;
    let bs = std::str::from_utf8(&payload[..sep])
        .map_err(|_| CertError::External("block-order claim: invalid utf8".into()))?;
    let as_ = std::str::from_utf8(&payload[sep + 1..])
        .map_err(|_| CertError::External("block-order claim: invalid utf8".into()))?;
    let before = parse_function(bs).map_err(|e| CertError::External(e.to_string()))?;
    let after = parse_function(as_).map_err(|e| CertError::External(e.to_string()))?;
    if !before_hash.is_zero() && before.hash() != before_hash {
        return Err(CertError::External(
            "block-order claim: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && after.hash() != after_hash {
        return Err(CertError::External(
            "block-order claim: after hash mismatch".into(),
        ));
    }
    check_block_order(&before, &after)
}

pub fn check_const_result_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    let sep = payload
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| CertError::External("constant-result claim: malformed payload".into()))?;
    let bs = std::str::from_utf8(&payload[..sep])
        .map_err(|_| CertError::External("constant-result claim: invalid utf8".into()))?;
    let as_ = std::str::from_utf8(&payload[sep + 1..])
        .map_err(|_| CertError::External("constant-result claim: invalid utf8".into()))?;
    let before = parse_function(bs).map_err(|e| CertError::External(e.to_string()))?;
    let after = parse_function(as_).map_err(|e| CertError::External(e.to_string()))?;
    if !before_hash.is_zero() && before.hash() != before_hash {
        return Err(CertError::External(
            "constant-result claim: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && after.hash() != after_hash {
        return Err(CertError::External(
            "constant-result claim: after hash mismatch".into(),
        ));
    }
    if !before.params.is_empty() {
        return Err(CertError::External(
            "constant-result claim: function has parameters".into(),
        ));
    }
    if before.facts.open_row
        || before
            .facts
            .effects
            .iter()
            .any(|e| !e.eq_ignore_ascii_case("alloc"))
    {
        return Err(CertError::External(
            "constant-result claim: function performs observable effects".into(),
        ));
    }
    let Some(c) = before.facts.constant else {
        return Err(CertError::External(
            "constant-result claim: before function has no proved constant fact".into(),
        ));
    };
    // Verify `before` contains no exits or observable side-effect ops.
    let mut has_calls = false;
    for b in &before.blocks {
        if b.term.kind == TermKind::Exit {
            return Err(CertError::External(
                "constant-result claim: before function may exit".into(),
            ));
        }
        for inst in &b.insts {
            match inst.op {
                Opcode::Sys
                | Opcode::Atomic
                | Opcode::MMIORead
                | Opcode::MMIOWrite
                | Opcode::Spawn
                | Opcode::Join
                | Opcode::CallIndirect => {
                    return Err(CertError::External(
                        "constant-result claim: before function performs impure operation".into(),
                    ));
                }
                Opcode::Call => has_calls = true,
                _ => {}
            }
        }
    }
    // Verify `after` is the exact specialization of `before` and only returns `Imm(c)`.
    let mut expected = before.clone();
    let mut rep = crate::types::Report::default();
    crate::sccp::specialize_constant_result(&mut expected, &mut rep);
    if expected.hash() != after.hash() {
        return Err(CertError::External(
            "constant-result claim: after is not the constant specialization of before".into(),
        ));
    }
    let mut saw_return = false;
    for b in &after.blocks {
        if b.term.kind == TermKind::Exit {
            return Err(CertError::External(
                "constant-result claim: after contains Exit terminator".into(),
            ));
        }
        if b.term.kind == TermKind::Return {
            saw_return = true;
            if b.term.value != Value::Imm(c) {
                return Err(CertError::External(
                    "constant-result claim: return does not match constant".into(),
                ));
            }
        }
    }
    if !saw_return {
        return Err(CertError::External(
            "constant-result claim: after has no return".into(),
        ));
    }
    // When self-contained (no calls), execute `before` directly in the MIR interpreter
    // to confirm totality and exact constant value with zero side effects.
    if !has_calls {
        let m = Module {
            entry: before.name.clone(),
            functions: vec![before],
            ..Module::default()
        };
        let run = crate::interp::interpret(&m, &[], 100_000)
            .map_err(|e| CertError::External(format!("constant-result claim: interp failed: {e}")))?;
        if run.trapped || run.exit != c || !run.stdout.is_empty() || !run.stderr.is_empty() {
            return Err(CertError::External(format!(
                "constant-result claim: execution returned {} (trapped={}), expected {c}",
                run.exit, run.trapped
            )));
        }
    }
    Ok(())
}

pub fn check_reference_lowering_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    crate::reference::check_reference_lowering_payload(before_hash, after_hash, payload)
}

pub fn check_witness_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    let sep = payload
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| CertError::External("witness claim: malformed payload".into()))?;
    let bs = std::str::from_utf8(&payload[..sep])
        .map_err(|_| CertError::External("witness claim: invalid utf8".into()))?;
    let as_ = std::str::from_utf8(&payload[sep + 1..])
        .map_err(|_| CertError::External("witness claim: invalid utf8".into()))?;
    let before = parse_function(bs).map_err(|e| CertError::External(e.to_string()))?;
    let after = parse_function(as_).map_err(|e| CertError::External(e.to_string()))?;
    if !before_hash.is_zero() && before.hash() != before_hash {
        return Err(CertError::External(
            "witness claim: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && after.hash() != after_hash {
        return Err(CertError::External(
            "witness claim: after hash mismatch".into(),
        ));
    }
    if before.hash() == after.hash() {
        return Ok(());
    }
    // Re-verify equivalence via value-graph translation validator or symbolic BV engine.
    let mut g = Graph::with_capacity(256);
    if let (Some(ra), Some(rb)) = (value_graph(&mut g, &before, None), value_graph(&mut g, &after, None))
        && hi_vg::prove(&g, ra, rb, hi_cert::VALUE_GRAPH_BUDGET)
    {
        return Ok(());
    }
    if crate::stripmine::symbolic_prove(&before, &after).is_some() {
        return Ok(());
    }
    Err(CertError::External(
        "witness claim: equivalence could not be re-checked".into(),
    ))
}

/// Returns the complete [`hi_cert::CheckerMap`] covering all 9 MIR-level claim
/// relations for [`hi_cert::ReflCert::verify`].
pub fn claim_checkers() -> CheckerMap {
    let mut map = CheckerMap::default();
    map.insert(REL_EQUATIONS.to_owned(), claim_checker(check_equations_payload));
    map.insert(REL_RANGES.to_owned(), claim_checker(check_ranges_payload));
    map.insert(
        REL_BLOCK_ORDER.to_owned(),
        claim_checker(check_block_order_payload),
    );
    map.insert(
        REL_CALL_SUMMARY.to_owned(),
        claim_checker(check_call_summary_payload),
    );
    map.insert(
        REL_CONST_RESULT.to_owned(),
        claim_checker(check_const_result_payload),
    );
    map.insert(
        REL_REFERENCE.to_owned(),
        claim_checker(check_reference_lowering_payload),
    );
    map.insert(
        REL_OVERFLOW.to_owned(),
        claim_checker(check_overflow_payload),
    );
    map.insert(
        REL_BPF_STACK.to_owned(),
        claim_checker(check_bpf_stack_payload),
    );
    map.insert(REL_WITNESS.to_owned(), claim_checker(check_witness_payload));
    map
}
