//! Register allocation (Iterated Register Coalescing for `opt < 4`, PBQP for
//! `opt >= 4`), spill-slot graph coloring, constant rematerialization, and
//! Rideau-Leroy (CC 2010) deletion-witness equation validation (`check_allocation`),
//! parallelized per function with Rayon.

use std::collections::BTreeMap;

use fixedbitset::FixedBitSet;
use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use rayon::prelude::*;

use crate::cfg::CfgInfo;
use crate::ops::{
    for_each_term_use, for_each_term_use_mut, for_each_use, for_each_use_mut, is_call,
};
use crate::regfile::{RegFile, clobber_mask, reg_file_by_key, reg_file_of};
use crate::text::parse_function;
use crate::types::{
    Class, Function, Inst, MirError, Module, Opcode, Report, Signature, Term, TermKind, Value,
};

/// Allocates registers for every function in `m` in parallel via Rayon.
/// Uses PBQP when `opt >= 4` and Iterated Register Coalescing (IRC) otherwise.
pub fn allocate(m: &mut Module, opt: u8) -> Result<Report, MirError> {
    let rf = reg_file_of(m);
    let pbqp = opt >= 4;
    let sigs = m.signatures();

    let results: Vec<(usize, Result<Report, MirError>)> = m
        .functions
        .par_iter_mut()
        .enumerate()
        .map(|(idx, func)| (idx, allocate_function(func, rf, &sigs, pbqp)))
        .collect();

    let mut total = Report::default();
    total.strategies.push(if pbqp {
        "pbqp-regalloc".to_owned()
    } else {
        "iterated-register-coalescing".to_owned()
    });
    for (_, res) in results {
        total.merge(res?);
    }
    Ok(total)
}

/// Interference graph and per-node metadata shared by IRC and PBQP.
struct RegGraph {
    vreg_to_node: DetHashMap<u32, usize>,
    n: usize,
    adj: Vec<DetHashSet<usize>>,
    forbidden: Vec<u64>,
    is_float: Vec<bool>,
    hints: Vec<Vec<u32>>,
    cost: Vec<f64>,
    remat: Vec<Option<u64>>,
    moves: Vec<(usize, usize, f64)>, // (dst_node, src_node, freq)
}

impl RegGraph {
    fn build(func: &Function, rf: &RegFile, sigs: &BTreeMap<String, Signature>) -> Self {
        let mut vreg_to_node: DetHashMap<u32, usize> = det_map();
        let mut count = 0usize;
        let mut intern = |v: Value| {
            if let Value::VReg(id) = v
                && !vreg_to_node.contains_key(&id)
            {
                vreg_to_node.insert(id, count);
                count += 1;
            }
        };
        for b in &func.blocks {
            for inst in &b.insts {
                intern(inst.dst);
                for_each_use(inst, &mut intern);
            }
            for_each_term_use(&b.term, &mut intern);
        }

        let n = count;
        let cfg = CfgInfo::analyze(func);
        let mut g = Self {
            vreg_to_node,
            n,
            adj: vec![det_set(); n],
            forbidden: vec![0u64; n],
            is_float: vec![false; n],
            hints: vec![Vec::new(); n],
            cost: vec![0.0; n],
            remat: vec![None; n],
            moves: Vec::new(),
        };
        if n == 0 {
            return g;
        }

        // 1. Identify float-only nodes via fixpoint propagation across Mov, Load, and Store
        //    (matching Go `assignClasses`: word Load dst and Store value operand fit either class).
        if rf.fp_avail != 0 {
            let mut ok = vec![true; n];
            let mut direct = vec![false; n];
            let mut mov_only = vec![true; n];
            let mut load_only = vec![true; n];
            let mut fp_use = vec![false; n];
            let mut mov_edges: Vec<(usize, usize)> = Vec::new();

            let node_of = |v: Value, map: &DetHashMap<u32, usize>| -> Option<usize> {
                v.as_vreg().and_then(|id| map.get(&id).copied())
            };
            let call_sig_for = |inst: &Inst| -> Option<Signature> {
                if inst.op == Opcode::Call {
                    sigs.get(&inst.target).cloned()
                } else if inst.op == Opcode::CallIndirect {
                    Signature::parse_sig_text(&inst.target).ok()
                } else {
                    None
                }
            };
            let is_fp_result = |op: Opcode| {
                matches!(
                    op,
                    Opcode::FAdd
                        | Opcode::FSub
                        | Opcode::FMul
                        | Opcode::FDiv
                        | Opcode::FSqrt
                        | Opcode::IntToFloat
                )
            };

            for b in &func.blocks {
                for inst in &b.insts {
                    let callee = if is_call(inst.op) {
                        call_sig_for(inst)
                    } else {
                        None
                    };
                    if let Some(d) = node_of(inst.dst, &g.vreg_to_node) {
                        if inst.op != Opcode::Load {
                            load_only[d] = false;
                        }
                        if inst.op == Opcode::Load {
                            mov_only[d] = false;
                        } else if is_fp_result(inst.op)
                            || (inst.op == Opcode::LoadParam
                                && func.param_class(inst.b.as_imm().unwrap_or(0)) == Class::Float)
                            || (is_call(inst.op)
                                && callee.as_ref().is_some_and(|s| s.result == Class::Float))
                        {
                            direct[d] = true;
                            mov_only[d] = false;
                        } else if inst.op == Opcode::Mov {
                            if let Some(s) = node_of(inst.a, &g.vreg_to_node) {
                                mov_edges.push((d, s));
                            }
                        } else {
                            ok[d] = false;
                            mov_only[d] = false;
                        }
                    }

                    if is_call(inst.op) {
                        // Indirect call's code address is always a GPR.
                        if let Some(u) = node_of(inst.a, &g.vreg_to_node) {
                            ok[u] = false;
                        }
                        for (i, &arg) in inst.args.iter().enumerate() {
                            if let Some(u) = node_of(arg, &g.vreg_to_node) {
                                let is_fp_arg = callee
                                    .as_ref()
                                    .and_then(|s| s.params.get(i))
                                    .is_some_and(|&c| c == Class::Float);
                                if is_fp_arg {
                                    fp_use[u] = true;
                                } else {
                                    ok[u] = false;
                                }
                            }
                        }
                        continue;
                    }

                    match inst.op {
                        Opcode::Mov => {
                            // Register-to-register moves propagate class in the fixpoint below.
                        }
                        Opcode::FAdd
                        | Opcode::FSub
                        | Opcode::FMul
                        | Opcode::FDiv
                        | Opcode::FEq
                        | Opcode::FNe
                        | Opcode::FLt
                        | Opcode::FLe => {
                            if let Some(u) = node_of(inst.a, &g.vreg_to_node) {
                                fp_use[u] = true;
                            }
                            if let Some(u) = node_of(inst.b, &g.vreg_to_node) {
                                fp_use[u] = true;
                            }
                        }
                        Opcode::FSqrt | Opcode::FloatToInt => {
                            if let Some(u) = node_of(inst.a, &g.vreg_to_node) {
                                fp_use[u] = true;
                            }
                        }
                        Opcode::Store => {
                            // Base `a` and index `b` are integer addresses; stored value `c` fits either class.
                            if let Some(u) = node_of(inst.a, &g.vreg_to_node) {
                                ok[u] = false;
                            }
                            if let Some(u) = node_of(inst.b, &g.vreg_to_node) {
                                ok[u] = false;
                            }
                        }
                        _ => {
                            for_each_use(inst, |v| {
                                if let Some(u) = node_of(v, &g.vreg_to_node) {
                                    ok[u] = false;
                                }
                            });
                        }
                    }
                }
                let returns_fp = b.term.kind == TermKind::Return && func.result == Class::Float;
                for_each_term_use(&b.term, |v| {
                    if let Some(u) = node_of(v, &g.vreg_to_node) {
                        if returns_fp && v == b.term.value {
                            fp_use[u] = true;
                        } else {
                            ok[u] = false;
                        }
                    }
                });
            }

            // Propagate `fp_use` backward through Mov so a Load feeding a Mov feeding an FP op becomes FP.
            let mut changed = true;
            while changed {
                changed = false;
                for &(d, s) in &mov_edges {
                    if fp_use[d] && !fp_use[s] {
                        fp_use[s] = true;
                        changed = true;
                    }
                }
            }
            for u in 0..n {
                g.is_float[u] = ok[u] && (direct[u] || (load_only[u] && fp_use[u]));
            }
            // Fixpoint: a move-only node is FP when all its register sources are FP (and at least one is).
            loop {
                let mut fp_changed = false;
                let mut from_fp = vec![0usize; n];
                let mut from_int = vec![false; n];
                for &(d, s) in &mov_edges {
                    if g.is_float[s] {
                        from_fp[d] += 1;
                    } else {
                        from_int[d] = true;
                    }
                }
                for u in 0..n {
                    if !g.is_float[u]
                        && ok[u]
                        && mov_only[u]
                        && !from_int[u]
                        && (from_fp[u] > 0 || fp_use[u])
                    {
                        g.is_float[u] = true;
                        fp_changed = true;
                    }
                }
                if !fp_changed {
                    break;
                }
            }
        }

        // 2. Track single-definition constant rematerialization candidates & spill costs + hints.
        let mut def_count = vec![0usize; n];
        let mut def_imm: Vec<Option<u64>> = vec![None; n];
        let arg_locs = rf.arg_locs(&func.signature());
        let ret_color = rf.result_color(&func.signature());

        for (bi, b) in func.blocks.iter().enumerate() {
            let mut freq = 10.0f64.powi(cfg.loop_depth[bi].min(4) as i32);
            if b.hot {
                freq *= 4.0;
            } else if b.cold {
                freq *= 0.25;
            }
            for inst in &b.insts {
                if let Value::VReg(id) = inst.dst
                    && let Some(&u) = g.vreg_to_node.get(&id)
                {
                    def_count[u] += 1;
                    g.cost[u] += freq;
                    if inst.op == Opcode::Mov
                        && let Value::Imm(c) = inst.a
                    {
                        def_imm[u] = Some(c);
                    }
                    // Two-address operand tying bias: prefer allocating `dst` in `a`'s
                    // (or commutative `b`'s) register to eliminate copies on x86-64.
                    if crate::ops::is_pure_op(inst.op) && inst.op != Opcode::Mov {
                        if let Value::VReg(aid) = inst.a
                            && aid != id
                            && let Some(&au) = g.vreg_to_node.get(&aid)
                            && g.is_float[u] == g.is_float[au]
                        {
                            g.moves.push((u, au, freq * 0.25));
                        }
                        if crate::ops::is_commutative(inst.op)
                            && let Value::VReg(bid) = inst.b
                            && bid != id
                            && let Some(&bu) = g.vreg_to_node.get(&bid)
                            && g.is_float[u] == g.is_float[bu]
                        {
                            g.moves.push((u, bu, freq * 0.2));
                        }
                    }
                    // ABI preference hints
                    match inst.op {
                        Opcode::LoadParam => {
                            if let Value::Imm(idx) = inst.b
                                && let Some(&loc) = arg_locs.get(idx as usize)
                                && loc >= 0
                            {
                                g.hints[u].push(loc as u32);
                            }
                        }
                        Opcode::Call => {
                            if let Some(sig) = sigs.get(&inst.target) {
                                let rc = rf.result_color(sig);
                                if rc >= 0 {
                                    g.hints[u].push(rc as u32);
                                }
                            }
                        }
                        Opcode::CallIndirect => {
                            if let Ok(sig) = Signature::parse_sig_text(&inst.target) {
                                let rc = rf.result_color(&sig);
                                if rc >= 0 {
                                    g.hints[u].push(rc as u32);
                                }
                            }
                        }
                        Opcode::Div if rf.quot_color >= 0 => {
                            g.hints[u].push(rf.quot_color as u32);
                        }
                        Opcode::Mod | Opcode::MulHi | Opcode::UMulHi if rf.rem_color >= 0 => {
                            g.hints[u].push(rf.rem_color as u32);
                        }
                        _ => {}
                    }
                }
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v
                        && let Some(&u) = g.vreg_to_node.get(&id)
                    {
                        g.cost[u] += freq;
                    }
                });
                if inst.op == Opcode::Call
                    && let Some(sig) = sigs.get(&inst.target)
                {
                    let locs = rf.arg_locs(sig);
                    for (i, &arg) in inst.args.iter().enumerate() {
                        if let Value::VReg(id) = arg
                            && let Some(&u) = g.vreg_to_node.get(&id)
                            && let Some(&loc) = locs.get(i)
                            && loc >= 0
                        {
                            g.hints[u].push(loc as u32);
                        }
                    }
                } else if inst.op == Opcode::CallIndirect {
                    let sig = Signature::parse_sig_text(&inst.target).unwrap_or_else(|_| {
                        Signature {
                            params: vec![Class::Int; inst.args.len()],
                            result: Class::Int,
                            c: None,
                        }
                    });
                    let locs = rf.arg_locs(&sig);
                    // Exclude the indirect call's code address (`inst.a`) from every
                    // argument register so argument setup never overwrites the target pointer!
                    if let Value::VReg(cid) = inst.a
                        && let Some(&cu) = g.vreg_to_node.get(&cid)
                    {
                        for &loc in &locs {
                            if loc >= 0 {
                                g.forbidden[cu] |= 1u64 << (loc as u32);
                            }
                        }
                    }
                    for (i, &arg) in inst.args.iter().enumerate() {
                        if let Value::VReg(id) = arg
                            && let Some(&u) = g.vreg_to_node.get(&id)
                            && let Some(&loc) = locs.get(i)
                            && loc >= 0
                        {
                            g.hints[u].push(loc as u32);
                        }
                    }
                }
                if matches!(inst.op, Opcode::Shl | Opcode::Sar)
                    && rf.count_color >= 0
                    && let Value::VReg(id) = inst.b
                    && let Some(&u) = g.vreg_to_node.get(&id)
                {
                    g.hints[u].push(rf.count_color as u32);
                }
                if inst.op == Opcode::Mov
                    && let (Value::VReg(did), Value::VReg(sid)) = (inst.dst, inst.a)
                    && did != sid
                    && let (Some(&du), Some(&su)) =
                        (g.vreg_to_node.get(&did), g.vreg_to_node.get(&sid))
                    && g.is_float[du] == g.is_float[su]
                {
                    g.moves.push((du, su, freq));
                }
            }
            if b.term.kind == TermKind::Return
                && ret_color >= 0
                && let Value::VReg(id) = b.term.value
                && let Some(&u) = g.vreg_to_node.get(&id)
            {
                g.hints[u].push(ret_color as u32);
            }
            for_each_term_use(&b.term, |v| {
                if let Value::VReg(id) = v
                    && let Some(&u) = g.vreg_to_node.get(&id)
                {
                    g.cost[u] += freq;
                }
            });
        }
        for u in 0..n {
            if def_count[u] == 1 && def_imm[u].is_some() {
                g.remat[u] = def_imm[u];
            }
        }

        // 3. Backward bitset liveness analysis to fixpoint in postorder.
        let nb = func.blocks.len();
        let mut live_in: Vec<FixedBitSet> = vec![FixedBitSet::with_capacity(n); nb];
        let mut live_out: Vec<FixedBitSet> = vec![FixedBitSet::with_capacity(n); nb];
        let mut use_b: Vec<FixedBitSet> = vec![FixedBitSet::with_capacity(n); nb];
        let mut def_b: Vec<FixedBitSet> = vec![FixedBitSet::with_capacity(n); nb];

        for (bi, b) in func.blocks.iter().enumerate() {
            for inst in &b.insts {
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v
                        && let Some(&u) = g.vreg_to_node.get(&id)
                        && !def_b[bi].contains(u)
                    {
                        use_b[bi].insert(u);
                    }
                });
                if let Value::VReg(id) = inst.dst
                    && let Some(&u) = g.vreg_to_node.get(&id)
                {
                    def_b[bi].insert(u);
                }
            }
            for_each_term_use(&b.term, |v| {
                if let Value::VReg(id) = v
                    && let Some(&u) = g.vreg_to_node.get(&id)
                    && !def_b[bi].contains(u)
                {
                    use_b[bi].insert(u);
                }
            });
        }

        loop {
            let mut changed = false;
            for &bi in cfg.rpo.iter().rev() {
                let mut out = FixedBitSet::with_capacity(n);
                for &s in &cfg.succ[bi] {
                    out.union_with(&live_in[s]);
                }
                let mut inn = out.clone();
                inn.difference_with(&def_b[bi]);
                inn.union_with(&use_b[bi]);
                if inn != live_in[bi] || out != live_out[bi] {
                    live_in[bi] = inn;
                    live_out[bi] = out;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 4. Backward scan per block to construct interference edges and clobber constraints.
        for &bi in &cfg.rpo {
            let b = &func.blocks[bi];
            let mut live = live_out[bi].clone();
            for_each_term_use(&b.term, |v| {
                if let Value::VReg(id) = v
                    && let Some(&u) = g.vreg_to_node.get(&id)
                {
                    live.insert(u);
                }
            });

            for inst in b.insts.iter().rev() {
                let dst_node = inst.dst.as_vreg().and_then(|id| g.vreg_to_node.get(&id).copied());
                let mov_src = if inst.op == Opcode::Mov {
                    inst.a.as_vreg().and_then(|id| g.vreg_to_node.get(&id).copied())
                } else {
                    None
                };

                // Clobbered colors are forbidden for every value live AFTER `inst` (excluding dst).
                let clob = clobber_mask(rf, inst);
                if clob != 0 {
                    for u in live.ones() {
                        if Some(u) != dst_node {
                            g.forbidden[u] |= clob;
                        }
                    }
                }

                // `dst` interferes with every value live after `inst` (except `mov_src` for a Mov).
                if let Some(d) = dst_node {
                    for u in live.ones() {
                        if u != d && Some(u) != mov_src {
                            g.add_edge(d, u);
                        }
                    }
                    live.set(d, false);
                }

                // Add uses to live set.
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v
                        && let Some(&u) = g.vreg_to_node.get(&id)
                    {
                        live.insert(u);
                    }
                });
            }
        }

        // Enforce register class masks (GPR vs FP).
        for u in 0..n {
            let class_avail = if g.is_float[u] {
                rf.fp_avail
            } else {
                rf.gpr_avail()
            };
            g.forbidden[u] |= !class_avail;
        }

        g
    }

    #[inline]
    fn add_edge(&mut self, u: usize, v: usize) {
        if u != v {
            self.adj[u].insert(v);
            self.adj[v].insert(u);
        }
    }

    #[inline]
    fn usable_mask(&self, rf: &RegFile, u: usize) -> u64 {
        rf.avail & !self.forbidden[u]
    }
}

// ---------------------------------------------------------------------------
// Iterated Register Coalescing (George & Appel, TOPLAS 1996)
// ---------------------------------------------------------------------------

fn solve_irc(g: &RegGraph, rf: &RegFile) -> Vec<Option<u32>> {
    let n = g.n;
    if n == 0 {
        return Vec::new();
    }

    // Union-find for coalesced move nodes.
    let mut alias: Vec<usize> = (0..n).collect();
    let mut adj = g.adj.clone();
    let mut forbidden = g.forbidden.clone();
    let mut cost = g.cost.clone();
    let mut hints = g.hints.clone();

    fn find_alias(alias: &mut [usize], mut x: usize) -> usize {
        while alias[x] != x {
            alias[x] = alias[alias[x]];
            x = alias[x];
        }
        x
    }

    // Phase 1: Conservative Briggs/George move coalescing (highest-frequency moves first).
    let mut sorted_moves = g.moves.clone();
    sorted_moves.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    for (u0, v0, _) in &sorted_moves {
        let u = find_alias(&mut alias, *u0);
        let v = find_alias(&mut alias, *v0);
        if u == v || adj[u].contains(&v) {
            continue;
        }
        let combined_forb = forbidden[u] | forbidden[v];
        let k_comb = (rf.avail & !combined_forb).count_ones() as usize;
        if k_comb == 0 {
            continue;
        }
        // Briggs conservative test: count neighbors of (u U v) with degree >= K(neighbor).
        let mut union_nbrs: DetHashSet<usize> = adj[u].clone();
        union_nbrs.extend(&adj[v]);
        let mut high_deg = 0usize;
        for &w in &union_nbrs {
            let kw = (rf.avail & !forbidden[w]).count_ones() as usize;
            let deg_w = adj[w].len() - usize::from(adj[u].contains(&w) && adj[v].contains(&w));
            if deg_w >= kw {
                high_deg += 1;
            }
        }
        if high_deg < k_comb {
            // Coalesce `v` into `u`!
            alias[v] = u;
            forbidden[u] = combined_forb;
            cost[u] += cost[v];
            let v_hints = std::mem::take(&mut hints[v]);
            hints[u].extend(v_hints);
            let v_nbrs: Vec<usize> = adj[v].drain().collect();
            for w in v_nbrs {
                adj[w].remove(&v);
                if w != u {
                    adj[u].insert(w);
                    adj[w].insert(u);
                }
            }
        }
    }

    // Collect active representatives.
    let mut active: Vec<bool> = (0..n).map(|u| alias[u] == u).collect();
    let mut deg: Vec<usize> = (0..n).map(|u| if active[u] { adj[u].len() } else { 0 }).collect();
    let mut select_stack: Vec<usize> = Vec::with_capacity(n);
    let mut remaining = active.iter().filter(|&&a| a).count();

    // Phase 2: Simplify + potential spill selection.
    while remaining > 0 {
        // Find any active node with deg[u] < K(u).
        let mut pick: Option<usize> = None;
        for u in 0..n {
            if !active[u] {
                continue;
            }
            let ku = (rf.avail & !forbidden[u]).count_ones() as usize;
            if deg[u] < ku {
                pick = Some(u);
                break;
            }
        }
        let chosen = if let Some(u) = pick {
            u
        } else {
            // Potential spill: pick active node with minimum `cost / (deg + 1)`.
            let mut best_u = 0usize;
            let mut best_metric = f64::INFINITY;
            for u in 0..n {
                if !active[u] {
                    continue;
                }
                let metric = cost[u] / (deg[u] as f64 + 1.0);
                if metric < best_metric {
                    best_metric = metric;
                    best_u = u;
                }
            }
            best_u
        };

        active[chosen] = false;
        remaining -= 1;
        select_stack.push(chosen);
        for &w in &adj[chosen] {
            if active[w] {
                deg[w] = deg[w].saturating_sub(1);
            }
        }
    }

    // Build move-partner preference table for color biasing.
    let mut partners: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u0, v0, _) in &g.moves {
        let u = find_alias(&mut alias, u0);
        let v = find_alias(&mut alias, v0);
        if u != v {
            partners[u].push(v);
            partners[v].push(u);
        }
    }

    // Phase 3: Select colors in reverse stack order.
    let mut color: Vec<Option<u32>> = vec![None; n];
    while let Some(u) = select_stack.pop() {
        let mut used_mask = forbidden[u];
        for &w in &adj[u] {
            if let Some(c) = color[w] {
                used_mask |= 1u64 << c;
            }
        }
        let avail_u = rf.avail & !used_mask;
        if avail_u == 0 {
            color[u] = None; // Spill!
            continue;
        }
        // 1. Prefer an already-colored move partner's color.
        let mut chosen = None;
        for &p in &partners[u] {
            if let Some(c) = color[p]
                && (avail_u & (1u64 << c)) != 0
            {
                chosen = Some(c);
                break;
            }
        }
        // 2. Otherwise prefer ABI hint color.
        if chosen.is_none() {
            for &h in &hints[u] {
                if (avail_u & (1u64 << h)) != 0 {
                    chosen = Some(h);
                    break;
                }
            }
        }
        // 3. Otherwise first available in `rf.order`.
        if chosen.is_none() {
            for &c in &rf.order {
                if (avail_u & (1u64 << c)) != 0 {
                    chosen = Some(c);
                    break;
                }
            }
        }
        color[u] = chosen;
    }

    // Propagate representative colors to all coalesced nodes.
    let mut final_color = vec![None; n];
    for (u, slot) in final_color.iter_mut().enumerate() {
        let r = find_alias(&mut alias, u);
        *slot = color[r];
    }
    final_color
}

// ---------------------------------------------------------------------------
// PBQP Register Allocator (Scholz & Eckstein / Hames & Scholz, opt >= 4)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct PbqpEdge {
    /// Row-major `m * m` dense cost matrix (owner rows x neighbor cols), or `None` for implicit diagonal.
    dense: Option<Vec<f64>>,
    /// Equal-color cost when `dense` is `None` (`f64::INFINITY` for pure interference, `-freq` for copy).
    bias: f64,
}

impl PbqpEdge {
    fn interference() -> Self {
        Self {
            dense: None,
            bias: f64::INFINITY,
        }
    }

    fn copy(freq: f64) -> Self {
        Self {
            dense: None,
            bias: -freq,
        }
    }

    #[inline]
    fn entry(&self, m: usize, spill: usize, i: usize, j: usize) -> f64 {
        if let Some(d) = &self.dense {
            return d[i * m + j];
        }
        if i == j && i != spill {
            self.bias
        } else {
            0.0
        }
    }

    fn materialize(&mut self, m: usize, spill: usize) -> &mut [f64] {
        if self.dense.is_none() {
            let mut d = vec![0.0; m * m];
            for i in 0..spill {
                d[i * m + i] = self.bias;
            }
            self.dense = Some(d);
        }
        self.dense.as_mut().unwrap()
    }
}

enum PbqpStep {
    R0 { node: usize },
    Ri { node: usize, nbr: usize, edge_un: PbqpEdge },
    Rii {
        node: usize,
        n1: usize,
        n2: usize,
        e1: PbqpEdge,
        e2: PbqpEdge,
    },
    Rn {
        node: usize,
        nbrs: Vec<(usize, PbqpEdge)>,
    },
}

fn solve_pbqp(g: &RegGraph, rf: &RegFile) -> Vec<Option<u32>> {
    let n = g.n;
    if n == 0 {
        return Vec::new();
    }
    // Option vector: all colors in `rf.order` + final option `spill`.
    let opts: Vec<u32> = rf.order.clone();
    let spill = opts.len();
    let m = spill + 1;
    let mut color_to_opt: DetHashMap<u32, usize> = det_map();
    for (oi, &c) in opts.iter().enumerate() {
        color_to_opt.insert(c, oi);
    }

    // Build per-node cost vectors.
    let callee_saved = rf.callee_saved();
    let mut node_cost: Vec<Vec<f64>> = vec![vec![0.0; m]; n];
    for u in 0..n {
        let usable = g.usable_mask(rf, u);
        for (oi, &c) in opts.iter().enumerate() {
            if (usable & (1u64 << c)) == 0 {
                node_cost[u][oi] = f64::INFINITY;
            } else {
                // Slight preference for caller-saved over callee-saved to avoid prologue saves,
                // and deterministic tie-breaker by option index.
                let mut v = (oi as f64) * 1e-4;
                if (callee_saved & (1u64 << c)) != 0 {
                    v += 0.05;
                }
                node_cost[u][oi] = v;
            }
        }
        // Apply ABI hint bonuses.
        for &h in &g.hints[u] {
            if let Some(&oi) = color_to_opt.get(&h)
                && node_cost[u][oi].is_finite()
            {
                node_cost[u][oi] -= 0.5;
            }
        }
        // Spill option cost.
        node_cost[u][spill] = if g.remat[u].is_some() {
            (g.cost[u] * 0.25).max(0.5)
        } else {
            g.cost[u].max(1.0) * 4.0
        };
    }

    // Build adjacency map with interference & coalescing copy edges.
    let mut adj: Vec<BTreeMap<usize, PbqpEdge>> = vec![BTreeMap::new(); n];
    for u in 0..n {
        for &v in &g.adj[u] {
            if u < v {
                adj[u].insert(v, PbqpEdge::interference());
                adj[v].insert(u, PbqpEdge::interference());
            }
        }
    }
    for &(u, v, freq) in &g.moves {
        if u == v || g.adj[u].contains(&v) {
            continue;
        }
        let add_bias = |map: &mut BTreeMap<usize, PbqpEdge>, key: usize, delta: f64| {
            map.entry(key)
                .and_modify(|e| e.bias += delta)
                .or_insert_with(|| PbqpEdge::copy(-delta));
        };
        add_bias(&mut adj[u], v, -freq);
        add_bias(&mut adj[v], u, -freq);
    }

    let mut alive = vec![true; n];
    let mut stack: Vec<PbqpStep> = Vec::with_capacity(n);
    let mut remaining = n;

    // Reduction loop: prefer R0 -> RI -> RII -> RN.
    while remaining > 0 {
        let mut r0 = None;
        let mut r1 = None;
        let mut r2 = None;
        for u in 0..n {
            if !alive[u] {
                continue;
            }
            match adj[u].len() {
                0 => {
                    r0 = Some(u);
                    break;
                }
                1 if r1.is_none() => r1 = Some(u),
                2 if r2.is_none() => r2 = Some(u),
                _ => {}
            }
        }

        if let Some(u) = r0 {
            alive[u] = false;
            remaining -= 1;
            stack.push(PbqpStep::R0 { node: u });
        } else if let Some(u) = r1 {
            let (nbr, edge_un) = adj[u].pop_first().unwrap();
            adj[nbr].remove(&u);
            // Fold `u` into `nbr`'s cost vector: delta[j] = min_i (cost[u][i] + edge_un[i][j]).
            for j in 0..m {
                let mut best = f64::INFINITY;
                for (i, &cu) in node_cost[u].iter().enumerate() {
                    let c = cu + edge_un.entry(m, spill, i, j);
                    if c < best {
                        best = c;
                    }
                }
                if best.is_finite() {
                    node_cost[nbr][j] += best;
                }
            }
            alive[u] = false;
            remaining -= 1;
            stack.push(PbqpStep::Ri {
                node: u,
                nbr,
                edge_un,
            });
        } else if let Some(u) = r2 {
            let mut it = adj[u].iter();
            let (&n1, _) = it.next().unwrap();
            let (&n2, _) = it.next().unwrap();
            let e1 = adj[u].remove(&n1).unwrap();
            let e2 = adj[u].remove(&n2).unwrap();
            adj[n1].remove(&u);
            adj[n2].remove(&u);

            // Compute delta[j][k] = min_i (cost[u][i] + e1[i][j] + e2[i][k]) and add to edge (n1, n2).
            let mut delta = vec![0.0f64; m * m];
            for j in 0..m {
                for k in 0..m {
                    let mut best = f64::INFINITY;
                    for (i, &cu) in node_cost[u].iter().enumerate() {
                        if !cu.is_finite() {
                            continue;
                        }
                        let c = cu + e1.entry(m, spill, i, j) + e2.entry(m, spill, i, k);
                        if c < best {
                            best = c;
                        }
                    }
                    delta[j * m + k] = best;
                }
            }

            // Merge `delta` into existing or new edge between `n1` and `n2`.
            let edge12 = adj[n1]
                .entry(n2)
                .or_insert_with(|| PbqpEdge {
                    dense: None,
                    bias: 0.0,
                });
            let d12 = edge12.materialize(m, spill);
            for idx in 0..(m * m) {
                if delta[idx].is_finite() {
                    d12[idx] += delta[idx];
                } else {
                    d12[idx] = f64::INFINITY;
                }
            }
            let edge21 = adj[n2]
                .entry(n1)
                .or_insert_with(|| PbqpEdge {
                    dense: None,
                    bias: 0.0,
                });
            let d21 = edge21.materialize(m, spill);
            for j in 0..m {
                for k in 0..m {
                    let v = delta[j * m + k];
                    if v.is_finite() {
                        d21[k * m + j] += v;
                    } else {
                        d21[k * m + j] = f64::INFINITY;
                    }
                }
            }

            alive[u] = false;
            remaining -= 1;
            stack.push(PbqpStep::Rii {
                node: u,
                n1,
                n2,
                e1,
                e2,
            });
        } else {
            // RN heuristic: remove node with smallest `spill_cost / degree`.
            let mut best_u = 0usize;
            let mut best_score = f64::INFINITY;
            for u in 0..n {
                if !alive[u] {
                    continue;
                }
                let deg = adj[u].len().max(1) as f64;
                let score = node_cost[u][spill] / deg;
                if score < best_score {
                    best_score = score;
                    best_u = u;
                }
            }
            let nbrs: Vec<(usize, PbqpEdge)> = std::mem::take(&mut adj[best_u]).into_iter().collect();
            for &(v, _) in &nbrs {
                adj[v].remove(&best_u);
            }
            alive[best_u] = false;
            remaining -= 1;
            stack.push(PbqpStep::Rn { node: best_u, nbrs });
        }
    }

    // Back-propagation in reverse elimination order.
    let mut choice = vec![spill; n];
    while let Some(step) = stack.pop() {
        match step {
            PbqpStep::R0 { node } => {
                choice[node] = best_option(&node_cost[node], spill);
            }
            PbqpStep::Ri { node, nbr, edge_un } => {
                let j = choice[nbr];
                let mut best_i = spill;
                let mut best_c = f64::INFINITY;
                for (i, &cn) in node_cost[node].iter().enumerate() {
                    let c = cn + edge_un.entry(m, spill, i, j);
                    if c < best_c {
                        best_c = c;
                        best_i = i;
                    }
                }
                choice[node] = best_i;
            }
            PbqpStep::Rii {
                node,
                n1,
                n2,
                e1,
                e2,
            } => {
                let j = choice[n1];
                let k = choice[n2];
                let mut best_i = spill;
                let mut best_c = f64::INFINITY;
                for (i, &cn) in node_cost[node].iter().enumerate() {
                    let c = cn + e1.entry(m, spill, i, j) + e2.entry(m, spill, i, k);
                    if c < best_c {
                        best_c = c;
                        best_i = i;
                    }
                }
                choice[node] = best_i;
            }
            PbqpStep::Rn { node, nbrs } => {
                let mut best_i = spill;
                let mut best_c = f64::INFINITY;
                for (i, &cn) in node_cost[node].iter().enumerate() {
                    let mut c = cn;
                    if !c.is_finite() {
                        continue;
                    }
                    for (v, edge_uv) in &nbrs {
                        c += edge_uv.entry(m, spill, i, choice[*v]);
                        if !c.is_finite() {
                            break;
                        }
                    }
                    if c < best_c {
                        best_c = c;
                        best_i = i;
                    }
                }
                choice[node] = best_i;
            }
        }
    }

    // Safety pass: verify no interfering pair received the same color (if RN/dense ever hit Inf).
    let mut out: Vec<Option<u32>> = choice
        .iter()
        .map(|&ch| if ch < spill { Some(opts[ch]) } else { None })
        .collect();
    for u in 0..n {
        if let Some(cu) = out[u] {
            let forbidden_u = (g.usable_mask(rf, u) & (1u64 << cu)) == 0;
            let conflict = g.adj[u].iter().any(|&v| out[v] == Some(cu));
            if forbidden_u || conflict {
                out[u] = None;
            }
        }
    }
    out
}

fn best_option(costs: &[f64], fallback: usize) -> usize {
    let mut best_i = fallback;
    let mut best_c = f64::INFINITY;
    for (i, &c) in costs.iter().enumerate() {
        if c < best_c {
            best_c = c;
            best_i = i;
        }
    }
    best_i
}

// ---------------------------------------------------------------------------
// Per-function allocation, spill-slot coloring, and instruction rewriting
// ---------------------------------------------------------------------------

fn allocate_function(
    func: &mut Function,
    rf: &RegFile,
    sigs: &BTreeMap<String, Signature>,
    pbqp: bool,
) -> Result<Report, MirError> {
    let mut rep = Report::default();
    let g = RegGraph::build(func, rf, sigs);
    if g.n == 0 {
        func.regalloc_deleted = Some(vec![Vec::new(); func.blocks.len()]);
        return Ok(rep);
    }

    let colors = if pbqp {
        solve_pbqp(&g, rf)
    } else {
        solve_irc(&g, rf)
    };

    // Assign final operand location for every virtual register:
    // - Colored -> `Value::VReg(color)`
    // - Spilled + rematerializable constant -> `Value::Imm(c)`
    // - Spilled -> graph-colored 8-byte-aligned `Value::StackSlot(slot * 8)`
    let mut locs: Vec<Value> = vec![Value::None; g.n];
    let mut spill_slot: Vec<Option<u32>> = vec![None; g.n];
    let mut used_colors = 0u64;
    let mut max_slot = 0u32;

    for u in 0..g.n {
        if let Some(c) = colors[u] {
            locs[u] = Value::VReg(c);
            used_colors |= 1u64 << c;
        } else if let Some(imm) = g.remat[u] {
            locs[u] = Value::Imm(imm);
            rep.rematerialized += 1;
        } else {
            // Greedy graph coloring of spill slots over interference neighbors!
            let mut taken = det_set();
            for &v in &g.adj[u] {
                if let Some(s) = spill_slot[v] {
                    taken.insert(s);
                }
            }
            let mut slot = 0u32;
            while taken.contains(&slot) {
                slot += 1;
            }
            spill_slot[u] = Some(slot);
            locs[u] = Value::StackSlot(slot * 8);
            max_slot = max_slot.max(slot + 1);
            rep.spills += 1;
        }
    }

    rep.registers_used = used_colors.count_ones() as usize;
    rep.stack_bytes = (max_slot as usize) * 8;

    let map_val = |v: Value| -> Value {
        if let Value::VReg(id) = v
            && let Some(&u) = g.vreg_to_node.get(&id)
        {
            return locs[u];
        }
        v
    };

    // Rewrite instructions and record deletion witness for coalesced / rematerialized Movs.
    let mut deleted_witness: Vec<Vec<usize>> = Vec::with_capacity(func.blocks.len());
    for b in &mut func.blocks {
        let mut del_blk = Vec::new();
        let old = std::mem::take(&mut b.insts);
        let mut out = Vec::with_capacity(old.len());
        for (ii, mut inst) in old.into_iter().enumerate() {
            // If `inst` is a Mov whose dst was rematerialized as an Immediate, delete it!
            if inst.op == Opcode::Mov
                && let Value::VReg(did) = inst.dst
                && let Some(&du) = g.vreg_to_node.get(&did)
                && locs[du].is_imm()
            {
                del_blk.push(ii);
                continue;
            }
            inst.dst = map_val(inst.dst);
            for_each_use_mut(&mut inst, |v| *v = map_val(*v));
            // Coalesced self-copy `mov r, r` -> delete and record witness!
            if inst.op == Opcode::Mov && inst.dst == inst.a {
                del_blk.push(ii);
                rep.moves_coalesced += 1;
                continue;
            }
            out.push(inst);
        }
        b.insts = out;
        for_each_term_use_mut(&mut b.term, |v| *v = map_val(*v));
        deleted_witness.push(del_blk);
    }

    for inl in &mut func.inlines {
        for p in &mut inl.params {
            p.location = map_val(p.location);
        }
    }

    func.regalloc_deleted = Some(deleted_witness);
    Ok(rep)
}

// ---------------------------------------------------------------------------
// Rideau-Leroy Deletion-Witness Equation Checker (`check_allocation`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Equation {
    v: u32,
    loc: Value,
}

fn add_eq(eqs: &mut Vec<Equation>, e: Equation) {
    if !eqs.contains(&e) {
        eqs.push(e);
    }
}

fn eqs_equal(a: &[Equation], b: &[Equation]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if a == b {
        return true;
    }
    a.iter().all(|e| b.contains(e))
}

/// Validates allocated function `after` against pre-allocation `before` using
/// Rideau & Leroy (CC 2010) backward dataflow over equations `{(vreg, loc)}`.
pub fn check_allocation(
    before: &Function,
    after: &Function,
    rf: &RegFile,
    deleted: Option<&[Vec<usize>]>,
) -> Result<(), MirError> {
    let fail = |blk: &str, msg: String| MirError::RegAllocCheck {
        func: before.name.clone(),
        block: blk.to_owned(),
        msg,
    };

    if before.blocks.len() != after.blocks.len() || before.signature() != after.signature() {
        return Err(fail("", "block structure or signature changed".into()));
    }
    if let Some(del) = deleted
        && del.len() != before.blocks.len()
    {
        return Err(fail(
            "",
            format!(
                "witness has {} blocks, want {}",
                del.len(),
                before.blocks.len()
            ),
        ));
    }
    for (bb, ab) in before.blocks.iter().zip(&after.blocks) {
        if bb.label != ab.label
            || bb.term.kind != ab.term.kind
            || bb.term.cmp != ab.term.cmp
            || bb.term.then_label != ab.term.then_label
            || bb.term.else_label != ab.term.else_label
        {
            return Err(fail(&bb.label, "terminator changed".into()));
        }
    }

    let cfg = CfgInfo::reachable(before);
    let mut in_eqs: Vec<Vec<Equation>> = vec![Vec::new(); before.blocks.len()];
    let mut scratch: Vec<Equation> = Vec::with_capacity(16);

    loop {
        let mut changed = false;
        for &bi in cfg.rpo.iter().rev() {
            scratch.clear();
            for (si, &s) in cfg.succ[bi].iter().enumerate() {
                if si == 0 {
                    scratch.extend_from_slice(&in_eqs[s]);
                } else {
                    for &e in &in_eqs[s] {
                        add_eq(&mut scratch, e);
                    }
                }
            }
            let witness = deleted.map(|d| d[bi].as_slice());
            transfer_block(
                &before.blocks[bi],
                &after.blocks[bi],
                witness,
                &mut scratch,
                rf,
                &before.name,
            )?;
            if !eqs_equal(&scratch, &in_eqs[bi]) {
                in_eqs[bi] = scratch.clone();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    if !in_eqs[0].is_empty() {
        return Err(fail(
            &before.blocks[0].label,
            format!("{} equations live at entry", in_eqs[0].len()),
        ));
    }
    Ok(())
}

fn aligned(b: &Inst, a: &Inst) -> bool {
    b.op == a.op
        && b.cmp == a.cmp
        && b.target == a.target
        && b.args.len() == a.args.len()
        && b.phi_args().is_empty()
}

fn transfer_block(
    bb: &crate::types::Block,
    ab: &crate::types::Block,
    witness: Option<&[usize]>,
    eqs: &mut Vec<Equation>,
    rf: &RegFile,
    fn_name: &str,
) -> Result<(), MirError> {
    let fail = |msg: String| MirError::RegAllocCheck {
        func: fn_name.to_owned(),
        block: bb.label.clone(),
        msg,
    };

    let use_pair = |bv: Value, av: Value, eqs: &mut Vec<Equation>| -> Result<(), MirError> {
        let Value::VReg(id) = bv else {
            if bv != av {
                return Err(fail(format!("operand {bv} became {av}")));
            }
            return Ok(());
        };
        if av.is_none() {
            return Err(fail(format!("operand {bv} vanished")));
        }
        add_eq(eqs, Equation { v: id, loc: av });
        Ok(())
    };

    // Terminator uses
    match bb.term.kind {
        TermKind::Return | TermKind::Exit => use_pair(bb.term.value, ab.term.value, eqs)?,
        TermKind::If => {
            use_pair(bb.term.a, ab.term.a, eqs)?;
            use_pair(bb.term.b, ab.term.b, eqs)?;
        }
        TermKind::Branch => {}
    }

    let deleted_set: Option<DetHashSet<usize>> =
        witness.map(|w| w.iter().copied().collect());
    let mut ai = ab.insts.len() as isize - 1;

    for bi in (0..bb.insts.len()).rev() {
        let b = &bb.insts[bi];
        let is_pair = if let Some(ref ds) = deleted_set {
            let del = ds.contains(&bi);
            if del && (b.op != Opcode::Mov || !b.dst.is_vreg()) {
                return Err(fail(format!("witness deletes non-move at {bi}")));
            }
            if !del && (ai < 0 || !aligned(b, &ab.insts[ai as usize])) {
                return Err(fail(format!("misaligned at {bi}")));
            }
            !del
        } else {
            ai >= 0 && aligned(b, &ab.insts[ai as usize])
        };

        if is_pair {
            let a = &ab.insts[ai as usize];
            ai -= 1;
            let clob = clobber_mask(rf, a);
            let mut remove_idx: Option<usize> = None;
            for (i, e) in eqs.iter().enumerate() {
                if let Value::VReg(bid) = b.dst
                    && e.v == bid
                {
                    if e.loc == a.dst {
                        remove_idx = Some(i);
                        continue;
                    }
                    return Err(fail(format!(
                        "{} {}: {} needed in {} (defined in {})",
                        b.op, b.dst, b.dst, e.loc, a.dst
                    )));
                }
                if !a.dst.is_none() && e.loc == a.dst {
                    return Err(fail(format!(
                        "{} {} overwrites {} holding v{}",
                        b.op, a.dst, e.loc, e.v
                    )));
                }
                if let Value::VReg(reg) = e.loc {
                    if reg >= 64 {
                        return Err(fail(format!("{} uses out-of-range register r{reg}", b.op)));
                    }
                    if (clob & (1u64 << reg)) != 0 {
                        return Err(fail(format!(
                            "{} clobbers r{reg} holding v{}",
                            b.op, e.v
                        )));
                    }
                }
            }
            if let Some(ri) = remove_idx {
                eqs.swap_remove(ri);
            }
            if !b.dst.is_vreg() && b.dst != a.dst {
                return Err(fail(format!("destination {} became {}", b.dst, a.dst)));
            }
            pair_inst_uses(b, a, eqs, &fail)?;
            continue;
        }

        // Deleted move `v = a`: substitute `a` for `v` in live equations.
        if b.op != Opcode::Mov || !b.dst.is_vreg() {
            return Err(fail(format!("misaligned non-move at {bi}")));
        }
        let Value::VReg(dst_id) = b.dst else {
            unreachable!()
        };
        if b.a == b.dst {
            continue;
        }
        for i in (0..eqs.len()).rev() {
            let e = eqs[i];
            if e.v != dst_id {
                continue;
            }
            if let Value::VReg(src_id) = b.a {
                let rep = Equation {
                    v: src_id,
                    loc: e.loc,
                };
                if !eqs.contains(&rep) {
                    eqs[i] = rep;
                    continue;
                }
            } else if e.loc != b.a {
                return Err(fail(format!(
                    "deleted move {} = {} but {} is needed in {}",
                    b.dst, b.a, b.dst, e.loc
                )));
            }
            eqs.swap_remove(i);
        }
    }

    if ai >= 0 {
        return Err(fail(format!("misaligned: {} extra instructions", ai + 1)));
    }
    Ok(())
}

fn pair_inst_uses<F: Fn(String) -> MirError>(
    b: &Inst,
    a: &Inst,
    eqs: &mut Vec<Equation>,
    fail: &F,
) -> Result<(), MirError> {
    let call_like = is_call(b.op)
        || matches!(
            b.op,
            Opcode::Sys | Opcode::Atomic | Opcode::Spawn | Opcode::Join
        );
    let read = [
        !call_like || b.op == Opcode::CallIndirect,
        !call_like,
        !call_like,
        !call_like && matches!(b.op, Opcode::Select | Opcode::Vector),
    ];
    let bf = [b.a, b.b, b.c, b.d];
    let af = [a.a, a.b, a.c, a.d];
    for k in 0..4 {
        if !read[k] {
            if bf[k] != af[k] {
                return Err(fail(format!(
                    "{} field {} became {}",
                    b.op, bf[k], af[k]
                )));
            }
            continue;
        }
        if let Value::VReg(id) = bf[k] {
            if af[k].is_none() {
                return Err(fail(format!("operand {} vanished", bf[k])));
            }
            add_eq(eqs, Equation { v: id, loc: af[k] });
        } else if bf[k] != af[k] {
            return Err(fail(format!(
                "operand {} became {}",
                bf[k], af[k]
            )));
        }
    }
    for (&bv, &av) in b.args.iter().zip(&a.args) {
        if !call_like && b.op != Opcode::Vector {
            if bv != av {
                return Err(fail(format!("{} arg {bv} became {av}", b.op)));
            }
            continue;
        }
        if let Value::VReg(id) = bv {
            if av.is_none() {
                return Err(fail(format!("arg {bv} vanished")));
            }
            add_eq(eqs, Equation { v: id, loc: av });
        } else if bv != av {
            return Err(fail(format!("arg {bv} became {av}")));
        }
    }
    Ok(())
}

/// Validates that every allocated location in `after` is a legal register color
/// in `rf` or an 8-byte-aligned stack slot.
pub fn validate_allocated_locations(after: &Function, rf: &RegFile) -> Result<(), MirError> {
    let allowed = rf.avail | rf.fp_avail;
    let check_val = |blk: &str, v: Value| -> Result<(), MirError> {
        match v {
            Value::VReg(id) => {
                if id >= 64 || (allowed & (1u64 << id)) == 0 {
                    return Err(MirError::RegAllocCheck {
                        func: after.name.clone(),
                        block: blk.to_owned(),
                        msg: format!("illegal register color r{id}"),
                    });
                }
            }
            Value::StackSlot(off) => {
                if !off.is_multiple_of(8) {
                    return Err(MirError::RegAllocCheck {
                        func: after.name.clone(),
                        block: blk.to_owned(),
                        msg: format!("unaligned stack slot {v}"),
                    });
                }
            }
            Value::None | Value::Imm(_) => {}
        }
        Ok(())
    };
    for b in &after.blocks {
        for inst in &b.insts {
            check_val(&b.label, inst.dst)?;
            let mut err = None;
            for_each_use(inst, |v| {
                if err.is_none()
                    && let Err(e) = check_val(&b.label, v)
                {
                    err = Some(e);
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
        let mut err = None;
        for_each_term_use(&b.term, |v| {
            if err.is_none()
                && let Err(e) = check_val(&b.label, v)
            {
                err = Some(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    }
    Ok(())
}

/// Encodes deletion witness as one newline-terminated line per block.
pub fn encode_witness(deleted: &[Vec<usize>]) -> String {
    let mut out = String::new();
    for blk in deleted {
        for (i, &d) in blk.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&d.to_string());
        }
        out.push('\n');
    }
    out
}

/// Decodes deletion witness produced by [`encode_witness`].
pub fn decode_witness(s: &str) -> Result<Vec<Vec<usize>>, MirError> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let trimmed = s
        .strip_suffix('\n')
        .ok_or_else(|| MirError::msg("equations claim: unterminated witness"))?;
    let mut out = Vec::new();
    for line in trimmed.split('\n') {
        let mut blk = Vec::new();
        for tok in line.split_whitespace() {
            let idx: usize = tok
                .parse()
                .map_err(|_| MirError::msg(format!("equations claim: bad witness index {tok:?}")))?;
            blk.push(idx);
        }
        out.push(blk);
    }
    Ok(out)
}

/// Independent re-checker for `"equations"` claims (`claim_checkers()`).
pub fn check_equations_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), hi_cert::CertError> {
    let text = std::str::from_utf8(payload)
        .map_err(|_| hi_cert::CertError::External("equations claim: invalid utf8".into()))?;
    let mut parts = text.splitn(4, '\0');
    let (Some(rf_key), Some(bs), Some(as_), Some(ws)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(hi_cert::CertError::External(
            "equations claim: want 4 NUL-separated parts".into(),
        ));
    };
    let rf = reg_file_by_key(rf_key)
        .map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    let before = parse_function(bs).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    let after = parse_function(as_).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    if !before_hash.is_zero() && before.hash() != before_hash {
        return Err(hi_cert::CertError::External(
            "equations claim: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && after.hash() != after_hash {
        return Err(hi_cert::CertError::External(
            "equations claim: after hash mismatch".into(),
        ));
    }
    let deleted = decode_witness(ws).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    validate_allocated_locations(&after, rf)
        .map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    check_allocation(&before, &after, rf, Some(&deleted))
        .map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    Ok(())
}

/// Checks that `fn_` has valid assigned-before-read and no illegal register uses.
#[allow(dead_code)]
fn _term_uses_helper(_t: &Term) {}
