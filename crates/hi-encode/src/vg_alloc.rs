//! Gated-SSA value-graph construction for allocated LIR and lifted machine code
//! (`value_graph_allocated`) and L2 equivalence proving (`prove_lifted`).
//!
//! Handles cyclic natural loops (`VgOp::Mu` / `VgOp::Eta`), mutable physical
//! registers, spill slots (`SlotLoad` / `SlotStore`), `IDiv` effects, call and
//! allocation clobber projections, and multi-exit `Choice` outcomes — matching
//! `hi_vg::prove` and `hi_cert::check_claim("machine-value-graph", ...)`.

use std::collections::HashMap;

use hi_base::{Idx, VgNodeId};
use hi_mir::{
    CfgInfo, Cond, Function, Inst, Opcode, RegFile, Target, Term, TermKind, Value, clobber_mask,
    eval_op, is_checked_op, is_speculatable,
};
use hi_vg::{Graph, VgOp, commuted_pair, intern_text, memory_neutral, world_text};

const WORLD_REG: i32 = -1;
const MEMORY_REG: i32 = -2;
const WORLD_SHAPE: u64 = 3;

/// Maximum node budget for L2 machine-value-graph proofs.
pub const VG_BUDGET: usize = 1 << 16;

/// Marker placed on `Inst::scope` by L2 lifters for non-tail `CALL`/`BL`/`JALR ra`
/// instructions so C23 `check_tail_jumps` can distinguish a call+return from a tail jump.
pub const NON_TAIL_CALL_SCOPE: i32 = -2;

/// Marker placed on `Inst::scope` by L2 lifters for lifted tail jumps.
pub const TAIL_JUMP_SCOPE: i32 = -1;

/// Marker placed on `Function::src.span` by L2 lifters when lifting the module entry function.
pub const LIFTED_ENTRY_SPAN: i32 = -1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum VgSort {
    Value,
    Memory,
    World,
}

fn sort_of(reg: i32) -> VgSort {
    match reg {
        WORLD_REG => VgSort::World,
        MEMORY_REG => VgSort::Memory,
        _ => VgSort::Value,
    }
}

fn call_clobbers(target: Target) -> Vec<i32> {
    match target {
        Target::X86_64 => vec![0, 1, 2, 6, 7, 8, 9, 10, 11],
        Target::AArch64 => (0..=18).collect(),
        Target::RiscV64 => {
            let mut v = vec![1, 5, 6, 7];
            v.extend(10..=17);
            v.extend(28..=31);
            v
        }
        Target::Bpf => vec![0, 1, 2, 3, 4, 5],
        Target::Wasm32 | Target::Wasm64 => Vec::new(),
    }
}

/// Builds a gated-SSA value graph for an allocated LIR or lifted machine-code
/// function in `g`, returning the `Outcome` root node ID.
pub fn value_graph_allocated(
    g: &mut Graph,
    func: &Function,
    rf: &RegFile,
    target: Target,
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

    // Compute innermost loop per block, parent loop per loop, and 1-based loop depth.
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
    let alloc_clobbers = if target == Target::X86_64 {
        vec![10i32, 11]
    } else {
        Vec::new()
    };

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
        rf,
        call_clobbers: call_clobbers(target),
        alloc_clobbers,
        tso: target == Target::X86_64,
        by_label,
        block_preds,
        block_state: vec![0; n],
        block_defs: vec![HashMap::new(); n],
        block_reach: vec![None; n],
        block_edge: vec![[None, None]; n],
        loop_of,
        loop_parent,
        loop_depth,
        loop_entries,
        loop_defs: vec![HashMap::new(); nl],
        loop_entry_cond: vec![None; nl],
        loop_exit_cond: vec![None; nl],
        loop_exit_visiting: vec![false; nl],
        patches: Vec::new(),
        world0: None,
        none_node: None,
        known: HashMap::new(),
        shapes: Vec::new(),
        variance: HashMap::new(),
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
                let mut cur = HashMap::new();
                b.evaluate_path(&path, &mut cur);
                let mem = b.read_path_reg(&path, &mut cur, MEMORY_REG);
                let val = match t.value {
                    Value::Imm(v) => b.konst(v),
                    Value::VReg(id) => b.read_path_reg(&path, &mut cur, id as i32),
                    Value::StackSlot(off) => {
                        let o = b.konst(off as u64);
                        b.op(VgOp::SlotLoad, &[mem, o])
                    }
                    Value::None => b.konst(0),
                };
                let world = b.read_path_reg(&path, &mut cur, WORLD_REG);
                let (key, cond) = if let Some(orig) = path.origin {
                    let k = format!("{}\x00{}", func.blocks[orig].label, func.blocks[path.chain[0]].label);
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
            let world = b.read_end(WORLD_REG, bi);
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

    // Sort events deterministically by shape (ties broken by label key).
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

    // Patch all pending loop mu nodes.
    let mut p_idx = 0;
    while p_idx < b.patches.len() && !b.failed {
        let p = b.patches[p_idx];
        p_idx += 1;
        let lp = &b.cfg.loops[p.loop_idx];
        let mut latches = lp.latches.clone();
        latches.sort_by(|&x, &y| b.func.blocks[x].label.cmp(&b.func.blocks[y].label));
        let next = b.join(lp.header, &latches, Some(p.loop_idx), p.reg);
        b.g.patch(p.mu, [p.init, next].as_slice());
    }

    if b.failed || events.is_empty() || b.g.len() > VG_BUDGET {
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
    (b.g.len() <= VG_BUDGET).then_some(root)
}

/// Checks C23 tail-call discipline: in non-eBPF, non-entry, non-C-ABI functions,
/// every call whose result reaches a `Return` with nothing else running after it
/// (only `Mov`/`Phi`/unconditional `Branch`) must end its block and be lowered as
/// a tail jump (not a frame-retaining call). eBPF is exempt per C23 (bounded calls).
pub fn check_tail_jumps(
    orig: &Function,
    lifted: &Function,
    target: Target,
) -> Result<(), String> {
    if target == Target::Bpf || orig.c.is_some() || lifted.src.span == LIFTED_ENTRY_SPAN {
        return Ok(());
    }
    let index: HashMap<&str, usize> = lifted
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label.as_str(), i))
        .collect();
    for (bi, b) in lifted.blocks.iter().enumerate() {
        for (ci, inst) in b.insts.iter().enumerate() {
            if !matches!(inst.op, Opcode::Call | Opcode::CallIndirect) {
                continue;
            }
            if let Some(jumps) = tail_returns(lifted, &index, bi, ci) {
                let ends_with_ret =
                    jumps == 0 && ci + 1 == b.insts.len() && b.term.kind == TermKind::Return;
                if !ends_with_ret || inst.scope == NON_TAIL_CALL_SCOPE {
                    return Err(format!(
                        "C23: call to {} in tail position returns into the frame: not a tail jump",
                        inst.target
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Reports whether the result of the call at `(bi, ci)` reaches a `TermKind::Return`
/// through only `Mov` instructions, `Phi` nodes, and unconditional `Branch`es,
/// returning the number of jumps crossed.
fn tail_returns(
    func: &Function,
    index: &HashMap<&str, usize>,
    bi: usize,
    ci: usize,
) -> Option<usize> {
    let mut carry: Vec<Value> = vec![func.blocks[bi].insts[ci].dst];
    let holds = |carry: &[Value], v: Value| carry.contains(&v);
    let set_carry = |carry: &mut Vec<Value>, dst: Value, copied: bool| {
        if let Some(pos) = carry.iter().position(|&c| c == dst) {
            carry.remove(pos);
        }
        if copied {
            carry.push(dst);
        }
    };
    let check_moves = |carry: &mut Vec<Value>, insts: &[Inst]| -> bool {
        for inst in insts {
            if inst.op != Opcode::Mov {
                return false;
            }
            let copied = holds(carry, inst.a);
            set_carry(carry, inst.dst, copied);
        }
        true
    };

    let mut b = &func.blocks[bi];
    if !check_moves(&mut carry, &b.insts[ci + 1..]) {
        return None;
    }
    for jumps in 0..func.blocks.len() {
        match b.term.kind {
            TermKind::Return => {
                return (holds(&carry, b.term.value) || b.term.value.is_none()).then_some(jumps);
            }
            TermKind::Branch => {}
            TermKind::If | TermKind::Exit => return None,
        }
        let &j = index.get(b.term.then_label.as_str())?;
        let next = &func.blocks[j];
        let phis = next
            .insts
            .iter()
            .take_while(|i| i.op == Opcode::Phi)
            .count();
        let mut copied = Vec::with_capacity(phis);
        for inst in &next.insts[..phis] {
            let incoming = inst
                .phi_args()
                .iter()
                .find(|a| a.pred == b.label)
                .map_or(Value::None, |a| a.value);
            copied.push(holds(&carry, incoming));
        }
        for (inst, is_c) in next.insts[..phis].iter().zip(copied) {
            set_carry(&mut carry, inst.dst, is_c);
        }
        if !check_moves(&mut carry, &next.insts[phis..]) {
            return None;
        }
        b = next;
    }
    None
}

/// Proves two functions (allocated MIR vs lifted machine code) semantically
/// equivalent via `hi_vg::prove`, enforcing C23 `check_tail_jumps` and
/// returning the serialized `"machine-value-graph"` proof payload on success.
pub fn prove_lifted(
    orig: &Function,
    lifted: &Function,
    rf: &RegFile,
    target: Target,
) -> Result<Vec<u8>, String> {
    check_tail_jumps(orig, lifted, target)?;
    let mut g = Graph::with_capacity(512);
    let Some(ra) = value_graph_allocated(&mut g, orig, rf, target) else {
        return Err(format!(
            "allocated MIR has no value graph (irreducible or over {VG_BUDGET} nodes)"
        ));
    };
    let Some(rb) = value_graph_allocated(&mut g, lifted, rf, target) else {
        return Err(format!(
            "lifted code has no value graph (irreducible or over {VG_BUDGET} nodes)"
        ));
    };
    let (reached, roots) = g.reachable(&[ra, rb]);
    let (na, nb) = (roots[0], roots[1]);
    if !hi_vg::prove(&reached, na, nb, VG_BUDGET) {
        return Err("value graphs of lifted code and allocated MIR not proved equal".to_owned());
    }
    Ok(hi_vg::encode_proof(&reached, na, nb))
}

#[derive(Clone, Copy)]
struct MuPatch {
    mu: VgNodeId,
    init: VgNodeId,
    loop_idx: usize,
    reg: i32,
}

#[derive(Clone)]
struct ExitPath {
    origin: Option<usize>,
    chain: Vec<usize>,
}

#[derive(Clone, Copy)]
struct VgEdge {
    from: usize,
    via: usize,
}

struct VgBuilder<'a> {
    g: &'a mut Graph,
    func: &'a Function,
    cfg: &'a CfgInfo,
    rf: &'a RegFile,
    call_clobbers: Vec<i32>,
    alloc_clobbers: Vec<i32>,
    tso: bool,
    by_label: Vec<usize>,
    block_preds: Vec<Vec<usize>>,
    block_state: Vec<u8>,
    block_defs: Vec<HashMap<i32, VgNodeId>>,
    block_reach: Vec<Option<VgNodeId>>,
    block_edge: Vec<[Option<VgNodeId>; 2]>,
    loop_of: Vec<Option<usize>>,
    loop_parent: Vec<Option<usize>>,
    loop_depth: Vec<u32>,
    loop_entries: Vec<Vec<usize>>,
    loop_defs: Vec<HashMap<i32, bool>>,
    loop_entry_cond: Vec<Option<VgNodeId>>,
    loop_exit_cond: Vec<Option<VgNodeId>>,
    loop_exit_visiting: Vec<bool>,
    patches: Vec<MuPatch>,
    world0: Option<VgNodeId>,
    none_node: Option<VgNodeId>,
    known: HashMap<VgNodeId, Option<u64>>,
    shapes: Vec<u64>,
    variance: HashMap<u64, Vec<u8>>,
    failed: bool,
}

impl VgBuilder<'_> {
    fn normalize_exit_value(&mut self, t: &Term, mut val: VgNodeId) -> (VgNodeId, VgNodeId) {
        if t.kind == TermKind::Exit {
            let mask = self.konst(0xff);
            val = self.op(VgOp::And, &[val, mask]);
            (self.konst(1), val)
        } else {
            (self.konst(0), val)
        }
    }

    fn konst(&mut self, v: u64) -> VgNodeId {
        self.g.add_node(VgOp::Const, v, None, &[])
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

    fn is_zero(&self, x: VgNodeId) -> bool {
        let n = self.g.node(x);
        n.op == VgOp::Const && n.imm == 0
    }

    fn is_one(&self, x: VgNodeId) -> bool {
        let n = self.g.node(x);
        n.op == VgOp::Const && n.imm == 1
    }

    fn is_compare(&self, x: VgNodeId) -> bool {
        matches!(self.g.node(x).op, VgOp::SetEq | VgOp::SetLt)
    }

    fn is_bool_node(&self, x: VgNodeId) -> bool {
        let n = self.g.node(x);
        if matches!(n.op, VgOp::SetEq | VgOp::SetLt) && n.kids.len() == 2 {
            return true;
        }
        if n.op == VgOp::Xor && n.kids.len() == 2 && self.is_one(n.kids[1]) {
            return self.is_bool_node(n.kids[0]);
        }
        false
    }

    fn op(&mut self, op: VgOp, kids: &[VgNodeId]) -> VgNodeId {
        if op == VgOp::Add && kids.len() == 2 {
            for i in 0..2 {
                let k = kids[i];
                let n = self.g.node(k);
                if n.op == VgOp::Sub
                    && n.kids.len() == 2
                    && n.imm == 0
                    && n.text.is_none()
                    && self.is_zero(n.kids[0])
                {
                    let sub_rhs = n.kids[1];
                    return self.g.add_node(VgOp::Sub, 0, None, &[kids[1 - i], sub_rhs]);
                }
            }
        }
        self.g.add_node(op, 0, None, kids)
    }

    fn constant_node(&mut self, x: VgNodeId) -> Option<u64> {
        if let Some(&c) = self.known.get(&x) {
            return c;
        }
        let n = self.g.node(x);
        let res = if n.op == VgOp::Const {
            Some(n.imm)
        } else {
            None
        };
        self.known.insert(x, res);
        res
    }

    fn not(&mut self, x: VgNodeId) -> VgNodeId {
        let n = self.g.node(x);
        if n.op == VgOp::Xor && n.kids.len() == 2 && self.is_one(n.kids[1]) {
            return n.kids[0];
        }
        if self.is_zero(x) {
            return self.konst(1);
        }
        if self.is_one(x) {
            return self.konst(0);
        }
        let one = self.konst(1);
        self.op(VgOp::Xor, &[x, one])
    }

    fn and(&mut self, x: VgNodeId, y: VgNodeId) -> VgNodeId {
        if self.is_one(x) || self.is_zero(y) {
            return y;
        }
        if self.is_one(y) || self.is_zero(x) {
            return x;
        }
        self.op(VgOp::And, &[x, y])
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

    fn tso_get(&self, inst: &Inst) -> bool {
        self.tso
            && inst.op == Opcode::Atomic
            && inst.target == hi_mir::ATOMIC_GET
            && inst.args.len() == 2
    }

    fn is_effect(&self, inst: &Inst) -> bool {
        if matches!(inst.op, Opcode::Div | Opcode::Mod) {
            return true;
        }
        if self.tso_get(inst) {
            return false;
        }
        match inst.op {
            Opcode::Phi
            | Opcode::Mov
            | Opcode::LoadParam
            | Opcode::Select
            | Opcode::DataAddr
            | Opcode::FuncAddr
            | Opcode::Argv
            | Opcode::Prefetch
            | Opcode::FrameAddr => false,
            _ => !is_speculatable(inst),
        }
    }

    fn writes_memory(&self, inst: &Inst) -> bool {
        if !self.is_effect(inst) {
            return false;
        }
        let vg_op = mir_to_vg_op(inst.op);
        !memory_neutral(vg_op, 0, intern_text(&inst.target))
    }

    fn inst_clobbers(&self, inst: &Inst) -> Vec<i32> {
        let mut out = Vec::new();
        match inst.op {
            Opcode::Div | Opcode::Mod => {
                if self.rf.quot_color >= 0 {
                    out.push(self.rf.quot_color);
                }
                if self.rf.rem_color >= 0 {
                    out.push(self.rf.rem_color);
                }
            }
            Opcode::Alloc => out.extend_from_slice(&self.alloc_clobbers),
            Opcode::Call
            | Opcode::CallIndirect
            | Opcode::Sys
            | Opcode::Spawn
            | Opcode::Join => {
                let mut m = clobber_mask(self.rf, inst);
                while m != 0 {
                    out.push(m.trailing_zeros() as i32);
                    m &= m - 1;
                }
                for &c in &self.call_clobbers {
                    if !out.contains(&c) {
                        out.push(c);
                    }
                }
            }
            _ => {}
        }
        out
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
                    self.loop_defs[li].insert(WORLD_REG, true);
                }
                if inst.dst.is_stack_slot() || self.writes_memory(inst) {
                    self.loop_defs[li].insert(MEMORY_REG, true);
                }
                if eff {
                    for c in self.inst_clobbers(inst) {
                        self.loop_defs[li].insert(c, true);
                    }
                }
            }
        }
        // Propagate inner loop definitions outward to ancestor loops.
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
        if reg == WORLD_REG || reg == MEMORY_REG {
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
        cur: &mut HashMap<i32, VgNodeId>,
        path: Option<&ExitPath>,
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
                        let w = self.read_cur(bi, cur, path, WORLD_REG);
                        let o = self.konst(off as u64);
                        let nw = self.op(VgOp::SlotStore, &[w, o, v]);
                        cur.insert(WORLD_REG, nw);
                        cur.insert(MEMORY_REG, nw);
                    }
                }
                _ => {}
            }
        }
    }

    fn read_cur(
        &mut self,
        bi: usize,
        cur: &mut HashMap<i32, VgNodeId>,
        path: Option<&ExitPath>,
        reg: i32,
    ) -> VgNodeId {
        if let Some(&v) = cur.get(&reg) {
            return v;
        }
        let v = if let Some(p) = path {
            if let Some(orig) = p.origin {
                let end_v = self.read_end(reg, orig);
                self.lift(end_v, self.loop_of[orig], None, sort_of(reg))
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
        cur: &mut HashMap<i32, VgNodeId>,
        path: Option<&ExitPath>,
        v: Value,
    ) -> VgNodeId {
        match v {
            Value::Imm(c) => self.konst(c),
            Value::VReg(id) => self.read_cur(bi, cur, path, id as i32),
            Value::StackSlot(off) => {
                let m = self.read_cur(bi, cur, path, MEMORY_REG);
                let o = self.konst(off as u64);
                self.op(VgOp::SlotLoad, &[m, o])
            }
            Value::None => self.konst(0),
        }
    }

    fn read_eff_val(
        &mut self,
        bi: usize,
        cur: &mut HashMap<i32, VgNodeId>,
        path: Option<&ExitPath>,
        v: Value,
    ) -> VgNodeId {
        if v.is_none() {
            self.none_node()
        } else {
            self.read_val(bi, cur, path, v)
        }
    }

    fn eval_one_inst(
        &mut self,
        bi: usize,
        inst: &Inst,
        cur: &mut HashMap<i32, VgNodeId>,
        path: Option<&ExitPath>,
    ) -> Option<VgNodeId> {
        match inst.op {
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
                let m = self.read_cur(bi, cur, path, MEMORY_REG);
                let a = self.read_eff_val(bi, cur, path, inst.a);
                let idx = self.read_eff_val(bi, cur, path, inst.b);
                let (a, idx) = if inst.op == Opcode::LoadByte {
                    self.byte_address(a, idx)
                } else {
                    (a, idx)
                };
                Some(self.load(inst.op, m, a, idx))
            }
            _ if self.tso_get(inst) => {
                let m = self.read_cur(bi, cur, path, MEMORY_REG);
                let a = self.read_eff_val(bi, cur, path, inst.args[0]);
                let idx = self.read_eff_val(bi, cur, path, inst.args[1]);
                Some(self.load(Opcode::Load, m, a, idx))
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
                    return Some(self.op(mir_to_vg_op(inst.op), &[a]));
                }
                if inst.op == Opcode::Sub
                    && let Value::Imm(imm) = inst.b
                {
                    let neg = self.konst(imm.wrapping_neg());
                    return Some(self.op(VgOp::Add, &[a, neg]));
                }
                let b = self.read_val(bi, cur, path, inst.b);
                Some(self.op(mir_to_vg_op(inst.op), &[a, b]))
            }
            Opcode::Div | Opcode::Mod => {
                let w = self.read_cur(bi, cur, path, WORLD_REG);
                let a = self.read_val(bi, cur, path, inst.a);
                let b = self.read_val(bi, cur, path, inst.b);
                let eff = self.op(VgOp::IDiv, &[w, a, b]);
                let nw = self.g.add_node(VgOp::Proj, 1, None, &[eff]);
                cur.insert(WORLD_REG, nw);
                let (quot, rem) = if self.rf.quot_color >= 0 && self.rf.rem_color >= 0 {
                    let q = 2 + self.rf.quot_color as u64;
                    let r = 2 + self.rf.rem_color as u64;
                    let qn = self.g.add_node(VgOp::Proj, q, None, &[eff]);
                    let rn = self.g.add_node(VgOp::Proj, r, None, &[eff]);
                    cur.insert(self.rf.quot_color, qn);
                    cur.insert(self.rf.rem_color, rn);
                    (q, r)
                } else {
                    (0, 2)
                };
                let which = if inst.op == Opcode::Div { quot } else { rem };
                Some(self.g.add_node(VgOp::Proj, which, None, &[eff]))
            }
            _ => {
                let w = self.read_cur(bi, cur, path, WORLD_REG);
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
                let vop = mir_to_vg_op(op);
                let txt = intern_text(&inst.target);
                let eff = self.g.add_node(vop, 0, txt, &kids);
                let nw = self.g.add_node(VgOp::Proj, 1, None, &[eff]);
                cur.insert(WORLD_REG, nw);
                if !memory_neutral(vop, 0, txt) {
                    cur.insert(MEMORY_REG, nw);
                }
                for c in self.inst_clobbers(inst) {
                    let cn = self.g.add_node(VgOp::Proj, 2 + c as u64, None, &[eff]);
                    cur.insert(c, cn);
                }
                Some(self.g.add_node(VgOp::Proj, 0, None, &[eff]))
            }
        }
    }

    fn exit_paths(&self, x: usize) -> Vec<ExitPath> {
        let mut paths = Vec::new();
        fn walk(b: &VgBuilder<'_>, c: usize, suffix: &[usize], out: &mut Vec<ExitPath>) {
            let mut chain = Vec::with_capacity(1 + suffix.len());
            chain.push(c);
            chain.extend_from_slice(suffix);
            if c == 0 {
                out.push(ExitPath {
                    origin: None,
                    chain,
                });
                return;
            }
            for &p in &b.block_preds[c] {
                if b.loop_of[p].is_none() && b.func.blocks[p].term.kind == TermKind::Branch {
                    walk(b, p, &chain, out);
                } else {
                    out.push(ExitPath {
                        origin: Some(p),
                        chain: chain.clone(),
                    });
                }
            }
        }
        walk(self, x, &[], &mut paths);
        paths
    }

    fn evaluate_path(&mut self, path: &ExitPath, cur: &mut HashMap<i32, VgNodeId>) {
        for &bi in &path.chain {
            self.evaluate_insts(bi, cur, Some(path));
        }
    }

    fn read_path_reg(
        &mut self,
        path: &ExitPath,
        cur: &mut HashMap<i32, VgNodeId>,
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
        let mut cur = HashMap::new();
        self.evaluate_insts(bi, &mut cur, None);
        self.block_defs[bi] = cur;
        self.block_state[bi] = 2;
        if self.g.len() > VG_BUDGET {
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
                let m = self.read_end(MEMORY_REG, p);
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
            let init = if bi == 0 || entries.is_empty() {
                self.start(reg)
            } else {
                self.join(bi, &entries, parent, reg)
            };
            if !carried {
                return init;
            }
            let depth = self.loop_depth[li] as u64;
            let mu = self
                .g
                .placeholder(VgOp::Mu, depth, world_text(sort_of(reg) != VgSort::Value));
            self.patches.push(MuPatch {
                mu,
                init,
                loop_idx: li,
                reg,
            });
            return mu;
        }
        let preds = self.block_preds[bi].clone();
        if preds.is_empty() {
            return self.start(reg);
        }
        self.join(bi, &preds, self.loop_of[bi], reg)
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
        fn walk(b: &VgBuilder<'_>, p: usize, via: usize, ctx: Option<usize>, out: &mut Vec<VgEdge>) {
            if !b.forwards(p, ctx) {
                out.push(VgEdge { from: p, via });
                return;
            }
            for &q in &b.block_preds[p] {
                walk(b, q, p, ctx, out);
            }
        }
        for &p in preds {
            walk(self, p, bi, ctx, &mut out);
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

    fn join(&mut self, bi: usize, preds: &[usize], ctx: Option<usize>, reg: i32) -> VgNodeId {
        let sort = sort_of(reg);
        let world = sort != VgSort::Value;
        let edges = self.edges(bi, preds, ctx);
        if edges.len() == 1 {
            let e = edges[0];
            let v = self.read_end(reg, e.from);
            return self.lift(v, self.loop_of[e.from], ctx, sort);
        }
        let mut arms: Vec<(VgNodeId, VgNodeId, u64)> = Vec::with_capacity(edges.len());
        for &e in &edges {
            let ec = self.edge_cond(e.from, e.via);
            let c = self.lift_cond(ec, self.loop_of[e.from], ctx);
            let ev = self.read_end(reg, e.from);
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
        let (op, imm, text, kids_len, k0, k1, all_kids) = {
            let n = self.g.node(x);
            if n.op == VgOp::World0
                || (n.op == VgOp::Proj && n.imm == 1)
                || n.op == VgOp::SlotStore
                || n.is_world()
            {
                return WORLD_SHAPE;
            }
            let k0 = n.kids.first().copied();
            let k1 = n.kids.get(1).copied();
            (n.op, n.imm, n.text, n.kids.len(), k0, k1, n.kids.clone())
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
            for &b in hi_vg::resolve_sym(t).as_bytes() {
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
        let _ = (k0, k1);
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
}

fn mir_to_vg_op(op: Opcode) -> VgOp {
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

#[allow(dead_code)]
fn _keep_imports_used(op: Opcode) -> bool {
    is_checked_op(op) && eval_op(op, 0, 0).is_some()
}
