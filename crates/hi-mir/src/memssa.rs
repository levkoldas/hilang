//! Module-wide ModRef summaries, pointer origin & escape analysis, MemorySSA
//! (Novillo 2007) redundant-load elimination and store-to-load forwarding, and
//! non-escaping aggregate scalar replacement (SROA).

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};

use crate::cfg::{CfgInfo, apply_vreg_subst};
use crate::ops::{for_each_use, max_vreg, vector_stores};
use crate::types::{Function, Inst, Module, Opcode, Report, Value};

/// Interprocedural memory effect summary for one function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModRef {
    pub mod_params: DetHashSet<usize>,
    pub mod_indirect: bool,
    pub captures: DetHashSet<usize>,
    pub reads: bool,
    pub allocates: bool,
}

impl ModRef {
    #[inline]
    pub fn writes(&self) -> bool {
        self.mod_indirect || !self.mod_params.is_empty()
    }
}

/// Computes sound ModRef summaries for every function in `m` via worklist fixpoint.
pub fn compute_mod_ref(m: &Module) -> DetHashMap<String, ModRef> {
    let mut sums: DetHashMap<String, ModRef> = det_map();
    for f in &m.functions {
        sums.insert(f.name.clone(), ModRef::default());
    }
    let mut callers: DetHashMap<String, Vec<usize>> = det_map();
    for (fi, f) in m.functions.iter().enumerate() {
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::Call && sums.contains_key(&inst.target) {
                    let list = callers.entry(inst.target.clone()).or_default();
                    if list.last().copied() != Some(fi) {
                        list.push(fi);
                    }
                }
            }
        }
    }

    let n = m.functions.len();
    let mut work: Vec<usize> = (0..n).rev().collect();
    let mut queued = vec![true; n];

    while let Some(fi) = work.pop() {
        queued[fi] = false;
        let f = &m.functions[fi];
        let next = summarize_function(f, &sums);
        let changed = sums.get(&f.name).is_none_or(|old| *old != next);
        if changed {
            sums.insert(f.name.clone(), next);
            if let Some(cs) = callers.get(&f.name) {
                for &ci in cs {
                    if !queued[ci] {
                        queued[ci] = true;
                        work.push(ci);
                    }
                }
            }
        }
    }
    sums
}

/// Tracks which parameter indices or allocation sites a VReg may originate from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct PtrOrigin {
    unknown: bool,
    params: u64,       // bitmask of parameter indices (0..64)
    allocs: Vec<u32>,  // sorted allocation VReg IDs
}

impl PtrOrigin {
    fn union_with(&mut self, other: &Self) -> bool {
        let mut ch = false;
        if other.unknown && !self.unknown {
            self.unknown = true;
            ch = true;
        }
        let np = self.params | other.params;
        if np != self.params {
            self.params = np;
            ch = true;
        }
        for &a in &other.allocs {
            if !self.allocs.contains(&a) {
                self.allocs.push(a);
                ch = true;
            }
        }
        if ch {
            self.allocs.sort_unstable();
        }
        ch
    }

    fn single_alloc(&self) -> Option<u32> {
        if !self.unknown && self.params == 0 && self.allocs.len() == 1 {
            Some(self.allocs[0])
        } else {
            None
        }
    }
}

fn compute_origins(func: &Function) -> Vec<PtrOrigin> {
    let n_regs = max_vreg(func) as usize + 1;
    let mut orig = vec![PtrOrigin::default(); n_regs];
    for _ in 0..8 {
        let mut changed = false;
        for b in &func.blocks {
            for inst in &b.insts {
                let Value::VReg(dst) = inst.dst else { continue };
                let d = dst as usize;
                let mut next = orig[d].clone();
                match inst.op {
                    Opcode::LoadParam => {
                        if let Value::Imm(idx) = inst.b {
                            if idx < 64 {
                                next.params |= 1u64 << idx;
                            } else {
                                next.unknown = true;
                            }
                        }
                    }
                    Opcode::Alloc => {
                        if !next.allocs.contains(&dst) {
                            next.allocs.push(dst);
                            next.allocs.sort_unstable();
                        }
                    }
                    Opcode::Mov => {
                        if let Value::VReg(a) = inst.a {
                            let oa = orig[a as usize].clone();
                            next.union_with(&oa);
                        }
                    }
                    Opcode::Add | Opcode::Sub => {
                        if let Value::VReg(a) = inst.a {
                            let oa = orig[a as usize].clone();
                            next.union_with(&oa);
                        }
                        if inst.op == Opcode::Add
                            && let Value::VReg(bv) = inst.b
                        {
                            let ob = orig[bv as usize].clone();
                            next.union_with(&ob);
                        }
                    }
                    Opcode::Select => {
                        if let Value::VReg(cv) = inst.c {
                            let oc = orig[cv as usize].clone();
                            next.union_with(&oc);
                        }
                        if let Value::VReg(dv) = inst.d {
                            let od = orig[dv as usize].clone();
                            next.union_with(&od);
                        }
                    }
                    Opcode::Phi => {
                        for arg in inst.phi_args() {
                            if let Value::VReg(av) = arg.value {
                                let oa = orig[av as usize].clone();
                                next.union_with(&oa);
                            }
                        }
                    }
                    Opcode::Load
                    | Opcode::Call
                    | Opcode::CallIndirect
                    | Opcode::Argv
                    | Opcode::DataAddr
                    | Opcode::ProfileBase
                    | Opcode::Join => {
                        next.unknown = true;
                    }
                    _ => {}
                }
                if next != orig[d] {
                    orig[d] = next;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    orig
}

fn summarize_function(func: &Function, sums: &DetHashMap<String, ModRef>) -> ModRef {
    let mut mr = ModRef::default();
    let orig = compute_origins(func);
    let mark_written = |mr: &mut ModRef, v: Value| {
        if let Value::VReg(id) = v {
            let o = &orig[id as usize];
            if o.unknown {
                mr.mod_indirect = true;
            }
            let mut bits = o.params;
            while bits != 0 {
                let p = bits.trailing_zeros() as usize;
                mr.mod_params.insert(p);
                bits &= bits - 1;
            }
        } else {
            mr.mod_indirect = true;
        }
    };
    let mark_captured = |mr: &mut ModRef, v: Value| {
        if let Value::VReg(id) = v {
            let mut bits = orig[id as usize].params;
            while bits != 0 {
                let p = bits.trailing_zeros() as usize;
                mr.captures.insert(p);
                bits &= bits - 1;
            }
        }
    };

    for b in &func.blocks {
        for inst in &b.insts {
            match inst.op {
                Opcode::Alloc | Opcode::HeapReset | Opcode::RegionExit | Opcode::FreeTop => {
                    mr.allocates = true;
                }
                Opcode::Load | Opcode::LoadByte | Opcode::HeapMark | Opcode::Argv => {
                    mr.reads = true;
                }
                Opcode::Store | Opcode::StoreByte => {
                    mark_written(&mut mr, inst.a);
                    mark_captured(&mut mr, inst.c);
                }
                Opcode::Vector => {
                    mr.reads = true;
                    if vector_stores(inst) {
                        mark_written(&mut mr, inst.a);
                    }
                }
                Opcode::Atomic => {
                    mr.reads = true;
                    if let Some(&base) = inst.args.first() {
                        mark_written(&mut mr, base);
                    }
                }
                Opcode::CallIndirect => {
                    // Use declared effect row on `func`: a pure function's indirect calls
                    // (closures) read captured memory but do not mutate unrelated heap objects.
                    mr.reads = true;
                    if !func.facts.pure || func.facts.open_row {
                        mr.mod_indirect = true;
                        mr.allocates = true;
                    }
                    for &a in &inst.args {
                        mark_captured(&mut mr, a);
                    }
                }
                Opcode::Sys | Opcode::MMIORead | Opcode::MMIOWrite | Opcode::Spawn
                | Opcode::Join => {
                    mr.reads = true;
                    mr.mod_indirect = true;
                    mr.allocates = true;
                    for &a in &inst.args {
                        mark_captured(&mut mr, a);
                    }
                }
                Opcode::Call => {
                    if let Some(callee) = sums.get(&inst.target) {
                        mr.reads |= callee.reads;
                        mr.allocates |= callee.allocates;
                        mr.mod_indirect |= callee.mod_indirect;
                        for &pi in &callee.mod_params {
                            if let Some(&arg) = inst.args.get(pi) {
                                mark_written(&mut mr, arg);
                            }
                        }
                        for &pi in &callee.captures {
                            if let Some(&arg) = inst.args.get(pi) {
                                mark_captured(&mut mr, arg);
                            }
                        }
                    } else {
                        mr.reads = true;
                        mr.mod_indirect = true;
                        mr.allocates = true;
                    }
                }
                _ => {}
            }
        }
        if b.term.kind == crate::types::TermKind::Return {
            mark_captured(&mut mr, b.term.value);
        }
    }
    mr
}

/// Represents a canonical memory location `(base_vreg, offset_val, is_byte)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MemLoc {
    base: Value,
    offset: Value,
    byte: bool,
}

fn may_alias_loc(
    loc: MemLoc,
    write_inst: &Inst,
    orig: &[PtrOrigin],
    escaped: &DetHashSet<u32>,
    sums: &DetHashMap<String, ModRef>,
) -> bool {
    let loc_alloc = loc
        .base
        .as_vreg()
        .and_then(|id| orig.get(id as usize))
        .and_then(PtrOrigin::single_alloc);

    match write_inst.op {
        Opcode::Store | Opcode::StoreByte => {
            // Same base? Check constant offsets.
            if write_inst.a == loc.base {
                let w_byte = write_inst.op == Opcode::StoreByte;
                if w_byte == loc.byte
                    && let (Value::Imm(o1), Value::Imm(o2)) = (loc.offset, write_inst.b)
                {
                    return o1 == o2;
                }
                return true;
            }
            // Distinct single allocations never alias.
            let w_alloc = write_inst
                .a
                .as_vreg()
                .and_then(|id| orig.get(id as usize))
                .and_then(PtrOrigin::single_alloc);
            if let (Some(a1), Some(a2)) = (loc_alloc, w_alloc) {
                return a1 == a2;
            }
            // If `loc` is a non-escaping allocation and the write is NOT to that allocation, no alias!
            if let Some(a1) = loc_alloc
                && !escaped.contains(&a1)
            {
                if let Some(wid) = write_inst.a.as_vreg() {
                    return orig[wid as usize].allocs.contains(&a1);
                }
                return false;
            }
            true
        }
        Opcode::Call => {
            if let Some(mr) = sums.get(&write_inst.target) {
                if !mr.writes() {
                    return false;
                }
                if let Some(a1) = loc_alloc
                    && !escaped.contains(&a1)
                {
                    // Only aliases if `a1` is passed as a modified parameter.
                    return mr.mod_params.iter().any(|&pi| {
                        write_inst
                            .args
                            .get(pi)
                            .and_then(|v| v.as_vreg())
                            .is_some_and(|id| orig[id as usize].allocs.contains(&a1))
                    });
                }
            }
            true
        }
        Opcode::Vector => vector_stores(write_inst),
        Opcode::Atomic
        | Opcode::Sys
        | Opcode::CallIndirect
        | Opcode::Fence
        | Opcode::HeapReset
        | Opcode::RegionExit
        | Opcode::FreeTop
        | Opcode::Spawn
        | Opcode::Join => true,
        _ => false,
    }
}

fn is_mem_def(inst: &Inst, sums: &DetHashMap<String, ModRef>) -> bool {
    match inst.op {
        Opcode::Store
        | Opcode::StoreByte
        | Opcode::Atomic
        | Opcode::Sys
        | Opcode::CallIndirect
        | Opcode::Fence
        | Opcode::HeapReset
        | Opcode::RegionExit
        | Opcode::FreeTop
        | Opcode::Spawn
        | Opcode::Join => true,
        Opcode::Vector => vector_stores(inst),
        Opcode::Call => sums.get(&inst.target).is_none_or(ModRef::writes),
        _ => false,
    }
}

/// Computes the set of allocation VRegs whose address escapes (stored into memory,
/// returned, or passed to a capturing call).
fn compute_escaped_allocs(
    func: &Function,
    orig: &[PtrOrigin],
    sums: &DetHashMap<String, ModRef>,
) -> DetHashSet<u32> {
    let mut esc = det_set();
    let mut mark = |v: Value| {
        if let Value::VReg(id) = v
            && let Some(o) = orig.get(id as usize)
        {
            for &a in &o.allocs {
                esc.insert(a);
            }
        }
    };
    for b in &func.blocks {
        for inst in &b.insts {
            match inst.op {
                Opcode::Store | Opcode::StoreByte => mark(inst.c),
                Opcode::Call => {
                    let mr = sums.get(&inst.target);
                    for (pi, &arg) in inst.args.iter().enumerate() {
                        if mr.is_none_or(|m| m.captures.contains(&pi)) {
                            mark(arg);
                        }
                    }
                }
                Opcode::CallIndirect | Opcode::Sys | Opcode::Spawn | Opcode::Atomic => {
                    for &arg in &inst.args {
                        mark(arg);
                    }
                }
                _ => {}
            }
        }
        if b.term.kind == crate::types::TermKind::Return {
            mark(b.term.value);
        }
    }
    esc
}

/// MemorySSA node representing a memory state version.
#[derive(Debug, Clone)]
enum MemNode {
    LiveOnEntry,
    Def {
        block: usize,
        inst: usize,
        prev: usize,
    },
    Phi {
        incoming: Vec<(usize, usize)>, // (pred_block, mem_node_id)
    },
}

/// Performs MemorySSA store-to-load forwarding and redundant load elimination on `func`.
pub fn optimize_memory(
    func: &mut Function,
    sums: &DetHashMap<String, ModRef>,
    walk_budget: usize,
    rep: &mut Report,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::analyze(func);
    let orig = compute_origins(func);
    let escaped = compute_escaped_allocs(func, &orig, sums);

    // 1. Identify blocks containing memory defs and place MemoryPhis at IDF.
    let mut def_blocks = Vec::new();
    for &bi in &cfg.rpo {
        if func.blocks[bi].insts.iter().any(|i| is_mem_def(i, sums)) {
            def_blocks.push(bi);
        }
    }
    let phi_blocks: DetHashSet<usize> = cfg.iterated_dominance_frontier(&def_blocks).into_iter().collect();

    let mut nodes: Vec<MemNode> = vec![MemNode::LiveOnEntry];
    let mut block_phi: DetHashMap<usize, usize> = det_map();
    for &bi in &cfg.rpo {
        if phi_blocks.contains(&bi) {
            let id = nodes.len();
            nodes.push(MemNode::Phi {
                incoming: Vec::new(),
            });
            block_phi.insert(bi, id);
        }
    }

    // 2. Rename MemorySSA over the dominator tree, recording memory version at each Load/LoadByte.
    let mut load_mem: DetHashMap<(usize, usize), usize> = det_map();
    let mut block_exit_mem: Vec<usize> = vec![0; func.blocks.len()];
    // Also record dominating loads per (mem_version, MemLoc) -> Value.
    let mut dom_loads: DetHashMap<(usize, MemLoc), (usize, Value)> = det_map();

    #[allow(clippy::too_many_arguments)]
    fn rename(
        bi: usize,
        mut cur_mem: usize,
        func: &Function,
        cfg: &CfgInfo,
        sums: &DetHashMap<String, ModRef>,
        block_phi: &DetHashMap<usize, usize>,
        nodes: &mut Vec<MemNode>,
        load_mem: &mut DetHashMap<(usize, usize), usize>,
        block_exit_mem: &mut [usize],
        dom_loads: &mut DetHashMap<(usize, MemLoc), (usize, Value)>,
    ) {
        if let Some(&pid) = block_phi.get(&bi) {
            cur_mem = pid;
        }
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            if matches!(inst.op, Opcode::Load | Opcode::LoadByte) {
                load_mem.insert((bi, ii), cur_mem);
                let loc = MemLoc {
                    base: inst.a,
                    offset: inst.b,
                    byte: inst.op == Opcode::LoadByte,
                };
                dom_loads.entry((cur_mem, loc)).or_insert((bi, inst.dst));
            } else if is_mem_def(inst, sums) {
                let id = nodes.len();
                nodes.push(MemNode::Def {
                    block: bi,
                    inst: ii,
                    prev: cur_mem,
                });
                cur_mem = id;
            }
        }
        block_exit_mem[bi] = cur_mem;
        for &s in &cfg.succ[bi] {
            if let Some(&pid) = block_phi.get(&s)
                && let MemNode::Phi { incoming, .. } = &mut nodes[pid]
            {
                incoming.push((bi, cur_mem));
            }
        }
        for &child in &cfg.dom_children[bi] {
            rename(
                child,
                cur_mem,
                func,
                cfg,
                sums,
                block_phi,
                nodes,
                load_mem,
                block_exit_mem,
                dom_loads,
            );
        }
    }

    rename(
        0,
        0,
        func,
        &cfg,
        sums,
        &block_phi,
        &mut nodes,
        &mut load_mem,
        &mut block_exit_mem,
        &mut dom_loads,
    );

    // 3. For each Load/LoadByte, walk up MemorySSA def chain (including agreeing MemPhis!)
    //    to forward a store (including masked StoreByte -> LoadByte VReg forwarding) or reuse a dominating load.
    let mut subst: DetHashMap<u32, Value> = det_map();
    let mut byte_masks: Vec<(usize, usize, Value, Value)> = Vec::new(); // (bi, ii, dst, src_vreg)
    let mut eliminated_insts: DetHashSet<(usize, usize)> = det_set();

    // Helper: walk MemorySSA from `start` for `loc`, returning `Some((val, needs_byte_mask))`.
    #[allow(clippy::too_many_arguments)]
    fn walk_mem(
        start: usize,
        bi: usize,
        ii: usize,
        loc: MemLoc,
        func: &Function,
        cfg: &CfgInfo,
        nodes: &[MemNode],
        dom_loads: &DetHashMap<(usize, MemLoc), (usize, Value)>,
        orig: &[PtrOrigin],
        escaped: &DetHashSet<u32>,
        sums: &DetHashMap<String, ModRef>,
        steps_left: &mut usize,
        visited_phis: &mut DetHashSet<usize>,
        rep: &mut Report,
    ) -> Option<(Value, bool)> {
        let mut cur = start;
        loop {
            if *steps_left == 0 {
                rep.mem_walk_budget_hits += 1;
                return None;
            }
            *steps_left -= 1;

            if let Some(&(lbi, lval)) = dom_loads.get(&(cur, loc))
                && lval != func.blocks[bi].insts[ii].dst
                && cfg.dominates(lbi, bi)
                && (lbi != bi
                    || func.blocks[bi].insts[..ii]
                        .iter()
                        .any(|prev| prev.dst == lval))
            {
                return Some((lval, false));
            }

            match &nodes[cur] {
                MemNode::LiveOnEntry => return None,
                MemNode::Def {
                    block: dbi,
                    inst: dii,
                    prev,
                } => {
                    let dinst = &func.blocks[*dbi].insts[*dii];
                    let same_kind = (dinst.op == Opcode::Store && !loc.byte)
                        || (dinst.op == Opcode::StoreByte && loc.byte);
                    if same_kind
                        && dinst.a == loc.base
                        && dinst.b == loc.offset
                        && cfg.dominates(*dbi, bi)
                    {
                        if loc.byte {
                            if let Value::Imm(imm) = dinst.c {
                                return Some((Value::Imm(imm & 0xff), false));
                            }
                            // Forward StoreByte VReg -> masked with `& 0xff`!
                            return Some((dinst.c, true));
                        }
                        return Some((dinst.c, false));
                    }
                    if may_alias_loc(loc, dinst, orig, escaped, sums) {
                        return None;
                    }
                    cur = *prev;
                }
                MemNode::Phi { incoming } => {
                    if incoming.is_empty() || !visited_phis.insert(cur) {
                        return None;
                    }
                    // Agreeing-MemPhi forwarding: if every non-self incoming version resolves
                    // to the exact same value, forward that value!
                    let mut agreed: Option<(Value, bool)> = None;
                    for &(_, inc_mem) in incoming {
                        if inc_mem == cur {
                            continue;
                        }
                        let sub = walk_mem(
                            inc_mem,
                            bi,
                            ii,
                            loc,
                            func,
                            cfg,
                            nodes,
                            dom_loads,
                            orig,
                            escaped,
                            sums,
                            steps_left,
                            visited_phis,
                            rep,
                        )?;
                        match agreed {
                            None => agreed = Some(sub),
                            Some(prev) if prev == sub => {}
                            Some(_) => return None,
                        }
                    }
                    return agreed;
                }
            }
        }
    }

    for &bi in &cfg.rpo {
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            if !matches!(inst.op, Opcode::Load | Opcode::LoadByte) {
                continue;
            }
            let Value::VReg(dst_id) = inst.dst else { continue };
            let loc = MemLoc {
                base: inst.a,
                offset: inst.b,
                byte: inst.op == Opcode::LoadByte,
            };
            let Some(&start_mem) = load_mem.get(&(bi, ii)) else {
                continue;
            };
            let mut steps_left = walk_budget;
            let mut visited_phis = det_set();
            if let Some((val, needs_mask)) = walk_mem(
                start_mem,
                bi,
                ii,
                loc,
                func,
                &cfg,
                &nodes,
                &dom_loads,
                &orig,
                &escaped,
                sums,
                &mut steps_left,
                &mut visited_phis,
                rep,
            ) {
                if needs_mask {
                    byte_masks.push((bi, ii, inst.dst, val));
                } else {
                    subst.insert(dst_id, val);
                    eliminated_insts.insert((bi, ii));
                }
            }
        }
    }

    if eliminated_insts.is_empty() && byte_masks.is_empty() {
        return false;
    }

    // Rewrite StoreByte->LoadByte VReg forwards in-place to `dst = and val, #255`!
    let mut count = eliminated_insts.len() + byte_masks.len();
    for (bi, ii, dst, src_val) in byte_masks {
        func.blocks[bi].insts[ii] = Inst::new(Opcode::And, dst, src_val, Value::Imm(0xff));
    }
    let _ = &mut count;
    for (bi, b) in func.blocks.iter_mut().enumerate() {
        let mut keep = Vec::with_capacity(b.insts.len());
        for (ii, inst) in b.insts.drain(..).enumerate() {
            if !eliminated_insts.contains(&(bi, ii)) {
                keep.push(inst);
            }
        }
        b.insts = keep;
    }
    if !subst.is_empty() {
        apply_vreg_subst(func, &subst);
    }
    rep.loads_eliminated += count;
    true
}

/// Scalar Replacement of Aggregates (SROA): eliminates non-escaping constant-size
/// `Opcode::Alloc` blocks across single OR multiple blocks (pointer-web SROA
/// following `Mov` / constant-offset `Add` aliases) whenever all uses are
/// constant-offset `Load`/`Store`/`FreeTop` and every load has a dominating
/// reaching store!
pub fn scalar_replace_aggregates(
    func: &mut Function,
    sums: &DetHashMap<String, ModRef>,
    rep: &mut Report,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::analyze(func);
    let orig = compute_origins(func);
    let escaped = compute_escaped_allocs(func, &orig, sums);

    let mut alloc_sites: Vec<(usize, usize, u32)> = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst.op == Opcode::Alloc
                && let Value::VReg(id) = inst.dst
                && !escaped.contains(&id)
                && inst.a.is_imm()
            {
                alloc_sites.push((bi, ii, id));
            }
        }
    }
    if alloc_sites.is_empty() {
        return false;
    }

    let mut changed = false;
    for (abi, _aii, alloc_id) in alloc_sites {
        // Build pointer web for `alloc_id`: maps web VReg -> word delta from `alloc_id`.
        let mut web: DetHashMap<u32, i64> = det_map();
        web.insert(alloc_id, 0);
        loop {
            let mut added = false;
            for b in &func.blocks {
                for inst in &b.insts {
                    let Value::VReg(dst) = inst.dst else { continue };
                    if web.contains_key(&dst) {
                        continue;
                    }
                    match inst.op {
                        Opcode::Mov => {
                            if let Value::VReg(src) = inst.a
                                && let Some(&d) = web.get(&src)
                            {
                                web.insert(dst, d);
                                added = true;
                            }
                        }
                        Opcode::Add => {
                            if let (Value::VReg(src), Value::Imm(off)) = (inst.a, inst.b)
                                && let Some(&d) = web.get(&src)
                                && (off as i64) % 8 == 0
                            {
                                web.insert(dst, d + (off as i64) / 8);
                                added = true;
                            }
                        }
                        Opcode::Sub => {
                            if let (Value::VReg(src), Value::Imm(off)) = (inst.a, inst.b)
                                && let Some(&d) = web.get(&src)
                                && (off as i64) % 8 == 0
                            {
                                web.insert(dst, d - (off as i64) / 8);
                                added = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !added {
                break;
            }
        }

        // Verify ALL uses of every VReg in `web` across the entire function are
        // constant-offset Load/Store, FreeTop, Prefetch, or web-internal Mov/Add/Sub.
        let mut ok = true;
        let mut has_loads = false;
        let mut store_blocks: DetHashSet<usize> = det_set();
        for (bi, b) in func.blocks.iter().enumerate() {
            for inst in &b.insts {
                let mut uses_web = false;
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v && web.contains_key(&id) {
                        uses_web = true;
                    }
                });
                if !uses_web {
                    continue;
                }
                if let Value::VReg(dst) = inst.dst && web.contains_key(&dst) {
                    continue; // web-internal alias
                }
                match inst.op {
                    Opcode::Store
                        if inst.a.as_vreg().is_some_and(|id| web.contains_key(&id))
                            && inst.b.is_imm()
                            && !inst.c.as_vreg().is_some_and(|id| web.contains_key(&id)) =>
                    {
                        store_blocks.insert(bi);
                    }
                    Opcode::Load
                        if inst.a.as_vreg().is_some_and(|id| web.contains_key(&id))
                            && inst.b.is_imm() =>
                    {
                        has_loads = true;
                    }
                    Opcode::FreeTop | Opcode::Prefetch
                        if inst.a.as_vreg().is_some_and(|id| web.contains_key(&id)) => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
            crate::ops::for_each_term_use(&b.term, |v| {
                if let Value::VReg(id) = v && web.contains_key(&id) {
                    ok = false;
                }
            });
        }
        if !ok {
            continue;
        }

        // Multi-block safety: all stores must occur in blocks that dominate all loads (or same block),
        // specifically: if all stores are in `abi` (or single block), every dominated block sees those exact slot values!
        if store_blocks.len() > 1 || (store_blocks.len() == 1 && !store_blocks.contains(&abi)) {
            continue;
        }
        // Check that every load in another block is dominated by `abi` and has no store AFTER it in `abi`.
        let mut slot_val: DetHashMap<i64, Value> = det_map();
        let mut subst: DetHashMap<u32, Value> = det_map();
        let mut remove_map: DetHashSet<(usize, usize)> = det_set();

        // First scan `abi` in order.
        for (ii, inst) in func.blocks[abi].insts.iter().enumerate() {
            if let Value::VReg(dst) = inst.dst && web.contains_key(&dst) {
                remove_map.insert((abi, ii));
                continue;
            }
            if inst.op == Opcode::Store
                && let (Some(base), Some(off)) = (inst.a.as_vreg(), inst.b.as_imm())
                && let Some(&delta) = web.get(&base)
            {
                slot_val.insert(delta + off as i64, inst.c);
                remove_map.insert((abi, ii));
            } else if inst.op == Opcode::Load
                && let (Value::VReg(did), Some(base), Some(off)) =
                    (inst.dst, inst.a.as_vreg(), inst.b.as_imm())
                && let Some(&delta) = web.get(&base)
            {
                let val = slot_val.get(&(delta + off as i64)).copied().unwrap_or(Value::Imm(0));
                subst.insert(did, val);
                remove_map.insert((abi, ii));
            } else if matches!(inst.op, Opcode::FreeTop | Opcode::Prefetch)
                && inst.a.as_vreg().is_some_and(|id| web.contains_key(&id))
            {
                remove_map.insert((abi, ii));
            }
        }

        // Now scan all other blocks dominated by `abi`!
        let mut multi_ok = true;
        for &bi in &cfg.rpo {
            if bi == abi {
                continue;
            }
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                if let Value::VReg(dst) = inst.dst && web.contains_key(&dst) {
                    remove_map.insert((bi, ii));
                    continue;
                }
                if inst.op == Opcode::Load
                    && let (Value::VReg(did), Some(base), Some(off)) =
                        (inst.dst, inst.a.as_vreg(), inst.b.as_imm())
                    && let Some(&delta) = web.get(&base)
                {
                    if !cfg.dominates(abi, bi) {
                        multi_ok = false;
                        break;
                    }
                    let val = slot_val.get(&(delta + off as i64)).copied().unwrap_or(Value::Imm(0));
                    subst.insert(did, val);
                    remove_map.insert((bi, ii));
                } else if matches!(inst.op, Opcode::FreeTop | Opcode::Prefetch)
                    && inst.a.as_vreg().is_some_and(|id| web.contains_key(&id))
                {
                    remove_map.insert((bi, ii));
                }
            }
            if !multi_ok {
                break;
            }
        }
        if !multi_ok {
            continue;
        }

        if !remove_map.is_empty() {
            for (bi, b) in func.blocks.iter_mut().enumerate() {
                let mut keep = Vec::with_capacity(b.insts.len());
                for (ii, inst) in b.insts.drain(..).enumerate() {
                    if !remove_map.contains(&(bi, ii)) {
                        keep.push(inst);
                    }
                }
                b.insts = keep;
            }
            if !subst.is_empty() {
                apply_vreg_subst(func, &subst);
                if has_loads {
                    rep.loads_eliminated += subst.len();
                }
            }
            rep.allocs_eliminated += 1;
            changed = true;
        }
    }

    changed
}
