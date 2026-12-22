//! Call-graph SCC & topological wave decomposition, Rayon-parallel exact
//! branch-and-bound inlining planner across weakly connected components, and
//! SSA-preserving function inliner.

use std::collections::BTreeMap;

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use rayon::prelude::*;

use crate::cfg::CfgInfo;
use crate::ops::{for_each_term_use_mut, for_each_use_mut, inst_count, max_vreg};
use crate::types::{
    Block, Function, InlineScope, Inst, Module, Opcode, PhiArg, Report, Term, TermKind, Value,
};

const INLINE_CALLER_CAP: usize = 400;
const INLINE_CALLEE_CAP: usize = 160;

// ---------------------------------------------------------------------------
// Tarjan SCC & Topological Wave Decomposition
// ---------------------------------------------------------------------------

/// Computes call-graph strongly connected components in bottom-up topological
/// order (callees appear before their callers).
pub fn call_graph_sccs(m: &Module) -> Vec<Vec<usize>> {
    let n = m.functions.len();
    let mut by_name: DetHashMap<&str, usize> = det_map();
    for (i, f) in m.functions.iter().enumerate() {
        by_name.insert(f.name.as_str(), i);
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (fi, f) in m.functions.iter().enumerate() {
        let mut seen = det_set();
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::Call
                    && let Some(&ci) = by_name.get(inst.target.as_str())
                    && seen.insert(ci)
                {
                    adj[fi].push(ci);
                }
            }
        }
        adj[fi].sort_unstable();
    }

    struct Tarjan<'a> {
        adj: &'a [Vec<usize>],
        index: usize,
        indices: Vec<usize>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        sccs: Vec<Vec<usize>>,
    }

    impl<'a> Tarjan<'a> {
        fn dfs(&mut self, v: usize) {
            self.indices[v] = self.index;
            self.lowlink[v] = self.index;
            self.index += 1;
            self.stack.push(v);
            self.on_stack[v] = true;

            for &w in &self.adj[v] {
                if self.indices[w] == usize::MAX {
                    self.dfs(w);
                    self.lowlink[v] = self.lowlink[v].min(self.lowlink[w]);
                } else if self.on_stack[w] {
                    self.lowlink[v] = self.lowlink[v].min(self.indices[w]);
                }
            }

            if self.lowlink[v] == self.indices[v] {
                let mut scc = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack[w] = false;
                    scc.push(w);
                    if w == v {
                        break;
                    }
                }
                scc.sort_unstable();
                self.sccs.push(scc);
            }
        }
    }

    let mut t = Tarjan {
        adj: &adj,
        index: 0,
        indices: vec![usize::MAX; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for v in 0..n {
        if t.indices[v] == usize::MAX {
            t.dfs(v);
        }
    }
    t.sccs
}

/// Groups SCCs into topological waves so all SCCs in wave `k` depend only on
/// SCCs in waves `< k`. Functions in different SCCs of the same wave can be
/// optimized and inlined concurrently via `rayon` with immutable callee snapshots!
pub fn call_graph_waves(m: &Module, sccs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n_funcs = m.functions.len();
    let n_sccs = sccs.len();
    if n_sccs == 0 {
        return Vec::new();
    }
    let mut by_name: DetHashMap<&str, usize> = det_map();
    for (i, f) in m.functions.iter().enumerate() {
        by_name.insert(f.name.as_str(), i);
    }
    let mut func_to_scc = vec![0usize; n_funcs];
    for (si, scc) in sccs.iter().enumerate() {
        for &fi in scc {
            func_to_scc[fi] = si;
        }
    }

    let mut scc_level = vec![0usize; n_sccs];
    // `sccs` is already in bottom-up topological order (callees before callers).
    for (si, scc) in sccs.iter().enumerate() {
        let mut level = 0usize;
        for &fi in scc {
            for b in &m.functions[fi].blocks {
                for inst in &b.insts {
                    if inst.op == Opcode::Call
                        && let Some(&ci) = by_name.get(inst.target.as_str())
                    {
                        let cs = func_to_scc[ci];
                        if cs != si {
                            level = level.max(scc_level[cs] + 1);
                        }
                    }
                }
            }
        }
        scc_level[si] = level;
    }

    let max_level = scc_level.iter().copied().max().unwrap_or(0);
    let mut waves: Vec<Vec<usize>> = vec![Vec::new(); max_level + 1];
    for (si, &lvl) in scc_level.iter().enumerate() {
        waves[lvl].push(si);
    }
    waves
}

// ---------------------------------------------------------------------------
// Exact Branch-and-Bound Inlining Planner (Rayon-parallel across WCCs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct InlineEdge {
    caller: usize,
    callee: usize,
    sites: usize,
    arg_cost: usize,
    weight: f64,
}

/// Result of [`plan_inlining`].
#[derive(Debug, Clone)]
pub struct InlinePlan {
    pub decisions: BTreeMap<(String, String), bool>,
    pub exact: bool,
    pub evals: usize,
    pub budget_hits: usize,
}

/// Computes an optimal (or budget-bounded) inlining plan over the call graph,
/// solving each weakly connected component in parallel via `rayon` and merging
/// deterministically.
pub fn plan_inlining(
    m: &Module,
    sccs: &[Vec<usize>],
    search_budget: usize,
) -> InlinePlan {
    let n = m.functions.len();
    if n == 0 {
        return InlinePlan {
            decisions: BTreeMap::new(),
            exact: true,
            evals: 0,
            budget_hits: 0,
        };
    }

    let mut by_name: DetHashMap<&str, usize> = det_map();
    for (i, f) in m.functions.iter().enumerate() {
        by_name.insert(f.name.as_str(), i);
    }
    let mut func_scc = vec![0usize; n];
    for (si, scc) in sccs.iter().enumerate() {
        for &fi in scc {
            func_scc[fi] = si;
        }
    }

    let sizes: Vec<usize> = m.functions.iter().map(inst_count).collect();
    let mut roots = det_set();
    if let Some(&ei) = by_name.get(m.entry.as_str()) {
        roots.insert(ei);
    }
    for exp in &m.exports {
        if let Some(&i) = by_name.get(exp.as_str()) {
            roots.insert(i);
        }
    }
    for intr in &m.interrupts {
        if let Some(&i) = by_name.get(intr.func.as_str()) {
            roots.insert(i);
        }
    }
    // Include functions whose address is taken (`FuncAddr`) or spawned (`Spawn`) as roots!
    for f in &m.functions {
        for b in &f.blocks {
            for inst in &b.insts {
                if matches!(inst.op, Opcode::FuncAddr | Opcode::Spawn)
                    && let Some(&i) = by_name.get(inst.target.as_str())
                {
                    roots.insert(i);
                }
            }
        }
    }

    // Collect legal acyclic caller -> callee edges (excluding self/mutual recursion & C-ABI callbacks).
    let mut all_edges: Vec<InlineEdge> = Vec::new();
    for (fi, f) in m.functions.iter().enumerate() {
        let cfg = CfgInfo::analyze(f);
        let mut by_callee: DetHashMap<usize, (usize, usize, f64)> = det_map();
        for (bi, b) in f.blocks.iter().enumerate() {
            let depth = cfg.loop_depth[bi].min(4);
            let mult = if b.hot {
                16.0
            } else if b.cold {
                1.0
            } else {
                4.0
            };
            let site_w = (8.0f64).powi(depth as i32) * mult;
            for inst in &b.insts {
                if inst.op != Opcode::Call {
                    continue;
                }
                let Some(&ci) = by_name.get(inst.target.as_str()) else {
                    continue;
                };
                if ci == fi || func_scc[ci] == func_scc[fi] {
                    continue; // recursive edge: never inline
                }
                if m.functions[ci].c.is_some()
                    || sizes[ci] > INLINE_CALLEE_CAP
                    || m.functions[ci].name.starts_with("hi%region%")
                    || m.functions[ci].name.starts_with("hi%evac%")
                {
                    continue;
                }
                if !m.functions[ci].facts.secret.is_empty() && f.facts.secret.is_empty() {
                    continue;
                }
                let entry = by_callee.entry(ci).or_insert((0, 0, 0.0));
                entry.0 += 1;
                entry.1 += inst.args.len() + 2;
                entry.2 += site_w;
            }
        }
        let mut callees: Vec<usize> = by_callee.keys().copied().collect();
        callees.sort_unstable();
        for ci in callees {
            let (sites, arg_cost, weight) = by_callee[&ci];
            all_edges.push(InlineEdge {
                caller: fi,
                callee: ci,
                sites,
                arg_cost,
                weight,
            });
        }
    }

    if all_edges.is_empty() {
        return InlinePlan {
            decisions: BTreeMap::new(),
            exact: true,
            evals: 0,
            budget_hits: 0,
        };
    }

    // Partition edges into weakly connected components of functions!
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for e in &all_edges {
        let ra = find(&mut parent, e.caller);
        let rb = find(&mut parent, e.callee);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi] = lo;
        }
    }

    let mut comp_edges: BTreeMap<usize, Vec<InlineEdge>> = BTreeMap::new();
    for e in all_edges {
        let root = find(&mut parent, e.caller);
        comp_edges.entry(root).or_default().push(e);
    }
    let comps: Vec<Vec<InlineEdge>> = comp_edges.into_values().collect();

    // Solve each WCC in parallel via Rayon!
    let results: Vec<WccSolution> = comps
        .par_iter()
        .map(|edges| solve_wcc(m, &sizes, &roots, edges, search_budget))
        .collect();

    let mut decisions = BTreeMap::new();
    let mut exact = true;
    let mut evals = 0usize;
    let mut budget_hits = 0usize;
    for (pairs, is_exact, count) in results {
        evals += count;
        if !is_exact {
            exact = false;
            budget_hits += 1;
        }
        for (k, v) in pairs {
            decisions.insert(k, v);
        }
    }

    InlinePlan {
        decisions,
        exact,
        evals,
        budget_hits,
    }
}

type WccSolution = (Vec<((String, String), bool)>, bool, usize);

fn solve_wcc(
    m: &Module,
    sizes: &[usize],
    roots: &DetHashSet<usize>,
    edges: &[InlineEdge],
    budget: usize,
) -> WccSolution {
    let k = edges.len();
    let mut nodes_in_wcc: Vec<usize> = Vec::new();
    for e in edges {
        if !nodes_in_wcc.contains(&e.caller) {
            nodes_in_wcc.push(e.caller);
        }
        if !nodes_in_wcc.contains(&e.callee) {
            nodes_in_wcc.push(e.callee);
        }
    }
    nodes_in_wcc.sort_unstable();

    // Evaluate objective for a full decision vector `choice`.
    let eval_plan = |choice: &[bool]| -> Option<(f64, usize)> {
        let mut eff_size: DetHashMap<usize, usize> = det_map();
        for &u in &nodes_in_wcc {
            eff_size.insert(u, sizes[u]);
        }
        // Propagate size bottom-up (multiple passes bounded by k).
        for _ in 0..=k {
            let mut changed = false;
            for (ei, e) in edges.iter().enumerate() {
                if !choice[ei] {
                    continue;
                }
                let callee_sz = eff_size[&e.callee];
                let delta = e.sites.saturating_mul(callee_sz).saturating_sub(e.arg_cost);
                let base_plus = sizes[e.caller].saturating_add(delta);
                let cur = eff_size[&e.caller];
                if base_plus > cur {
                    eff_size.insert(e.caller, base_plus);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Check hard size constraints for every caller that inlined at least one edge.
        let mut caller_inlined = det_set();
        for (ei, e) in edges.iter().enumerate() {
            if choice[ei] {
                caller_inlined.insert(e.caller);
            }
        }
        for &u in &caller_inlined {
            let sz = eff_size[&u];
            if sz > INLINE_CALLER_CAP {
                return None;
            }
            let sb = m.functions[u].facts.size_budget;
            if sb > 0 && sz * 16 > sb {
                return None;
            }
        }

        // Determine alive functions (roots + targets of kept edges).
        let mut alive = det_set();
        for &u in &nodes_in_wcc {
            if roots.contains(&u) {
                alive.insert(u);
            }
        }
        if alive.is_empty() {
            // Standalone WCC without explicit root: treat callers with no incoming edge as roots.
            let callees: DetHashSet<usize> = edges.iter().map(|e| e.callee).collect();
            for &u in &nodes_in_wcc {
                if !callees.contains(&u) {
                    alive.insert(u);
                }
            }
        }
        for _ in 0..=k {
            let mut added = false;
            for (ei, e) in edges.iter().enumerate() {
                if !choice[ei] && alive.contains(&e.caller) && alive.insert(e.callee) {
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        let mut obj = 0.0f64;
        for &u in &nodes_in_wcc {
            if alive.contains(&u) {
                obj += eff_size[&u] as f64;
            }
        }
        let mut inlined_count = 0usize;
        for (ei, e) in edges.iter().enumerate() {
            if choice[ei] {
                inlined_count += 1;
            } else {
                obj += 6.0 * e.weight;
            }
        }
        Some((obj, inlined_count))
    };

    // Exact liveness-branching + per-caller 0-1 knapsack solver (matching Go `inline_plan.go`).
    // Branching over non-root callee liveness (typically <= 6 nodes -> <= 64 states) rather
    // than 2^|edges| yields exact global optimality orders of magnitude faster!

    // Topological order of WCC nodes: callees before callers!
    let mut in_edges_by_callee: DetHashMap<usize, Vec<usize>> = det_map();
    let mut out_edges_by_caller: DetHashMap<usize, Vec<usize>> = det_map();
    let mut in_deg: DetHashMap<usize, usize> = det_map();
    for &u in &nodes_in_wcc {
        in_deg.insert(u, 0);
    }
    for (ei, e) in edges.iter().enumerate() {
        in_edges_by_callee.entry(e.callee).or_default().push(ei);
        out_edges_by_caller.entry(e.caller).or_default().push(ei);
        *in_deg.entry(e.caller).or_insert(0) += 1;
    }
    let mut topo_callees_first: Vec<usize> = Vec::with_capacity(nodes_in_wcc.len());
    let mut q: std::collections::VecDeque<usize> = nodes_in_wcc
        .iter()
        .copied()
        .filter(|u| in_deg.get(u).copied().unwrap_or(0) == 0)
        .collect();
    while let Some(u) = q.pop_front() {
        topo_callees_first.push(u);
        if let Some(inc) = in_edges_by_callee.get(&u) {
            for &ei in inc {
                let caller = edges[ei].caller;
                if let Some(d) = in_deg.get_mut(&caller) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        q.push_back(caller);
                    }
                }
            }
        }
    }
    for &u in &nodes_in_wcc {
        if !topo_callees_first.contains(&u) {
            topo_callees_first.push(u);
        }
    }

    // Choice nodes: non-root callees that have incoming inlineable edges.
    let mut choice_nodes: Vec<usize> = Vec::new();
    for &u in &topo_callees_first {
        if !roots.contains(&u) && in_edges_by_callee.contains_key(&u) {
            choice_nodes.push(u);
        }
    }

    let mut best = vec![false; k];
    let (mut best_obj, mut best_inlined) = eval_plan(&best).unwrap_or((f64::INFINITY, 0));
    // Seed with greedy heuristic incumbent.
    let mut greedy = vec![false; k];
    for (ei, e) in edges.iter().enumerate() {
        if 6.0 * e.weight >= (e.sites * sizes[e.callee]) as f64 {
            greedy[ei] = true;
        }
    }
    if let Some((g_obj, g_cnt)) = eval_plan(&greedy)
        && (g_obj < best_obj || (g_obj == best_obj && g_cnt < best_inlined))
    {
        best = greedy;
        best_obj = g_obj;
        best_inlined = g_cnt;
    }

    let mut evals = 1usize;
    let mut exhausted = false;

    // Solve all edges optimally for a given `dead_callee` assignment (callees-first).
    let solve_for_liveness = |dead: &DetHashSet<usize>,
                              evals: &mut usize,
                              exhausted: &mut bool|
     -> Option<Vec<bool>> {
        let mut choice = vec![false; k];
        let mut eff_size: DetHashMap<usize, usize> = det_map();
        let mut eff_q: DetHashMap<usize, f64> = det_map();

        for &u in &topo_callees_first {
            let base_sz = sizes[u];
            let mut cur_sz = base_sz;
            let mut cur_q = base_sz as f64;
            let mut free: Vec<(usize, usize, f64)> = Vec::new(); // (ei, growth, saving)

            if let Some(outs) = out_edges_by_caller.get(&u) {
                for &ei in outs {
                    let e = &edges[ei];
                    let g = e.callee;
                    let g_sz = eff_size.get(&g).copied().unwrap_or(sizes[g]);
                    let g_q = eff_q.get(&g).copied().unwrap_or(sizes[g] as f64);
                    let growth = e.sites.saturating_mul(g_sz).saturating_sub(e.arg_cost);
                    let inl_q_delta = (e.sites as f64) * g_q - (e.arg_cost as f64);
                    let call_cost = 6.0 * e.weight;

                    if dead.contains(&g) {
                        // Dead callee MUST be inlined at every site!
                        if cur_sz + growth > INLINE_CALLER_CAP {
                            return None;
                        }
                        choice[ei] = true;
                        cur_sz += growth;
                        cur_q += inl_q_delta;
                    } else {
                        let saving = call_cost - inl_q_delta;
                        if saving > 0.0 {
                            if growth == 0 {
                                choice[ei] = true;
                                cur_q += inl_q_delta;
                            } else {
                                free.push((ei, growth, saving));
                                cur_q += call_cost;
                            }
                        } else {
                            cur_q += call_cost;
                        }
                    }
                }
            }

            if !free.is_empty() {
                let rem_cap = INLINE_CALLER_CAP.saturating_sub(cur_sz);
                let total_free_growth: usize = free.iter().map(|&(_, g, _)| g).sum();
                if total_free_growth <= rem_cap {
                    // All profitable free edges fit!
                    for &(ei, growth, saving) in &free {
                        choice[ei] = true;
                        cur_sz += growth;
                        cur_q -= saving;
                    }
                } else {
                    // Exact small 0-1 knapsack branch-and-bound on `free` (sorted by saving/growth).
                    free.sort_by(|a, b| {
                        let ra = a.2 / (a.1.max(1) as f64);
                        let rb = b.2 / (b.1.max(1) as f64);
                        rb.total_cmp(&ra).then_with(|| a.0.cmp(&b.0))
                    });
                    let mut best_sav = 0.0f64;
                    let mut best_mask: Vec<bool> = vec![false; free.len()];
                    let mut cur_mask: Vec<bool> = vec![false; free.len()];

                    #[allow(clippy::too_many_arguments)]
                    fn ks_dfs(
                        free: &[(usize, usize, f64)],
                        idx: usize,
                        cap: usize,
                        sav: f64,
                        cur_mask: &mut [bool],
                        best_sav: &mut f64,
                        best_mask: &mut [bool],
                        evals: &mut usize,
                        budget: usize,
                        exhausted: &mut bool,
                    ) {
                        if *evals >= budget {
                            *exhausted = true;
                            return;
                        }
                        if sav > *best_sav {
                            *best_sav = sav;
                            best_mask.copy_from_slice(cur_mask);
                        }
                        if idx == free.len() {
                            *evals += 1;
                            return;
                        }
                        // Fractional-knapsack upper bound!
                        let mut ub = sav;
                        let mut rcap = cap;
                        for &(_, g, s) in &free[idx..] {
                            if g <= rcap {
                                ub += s;
                                rcap -= g;
                            } else {
                                ub += s * (rcap as f64) / (g as f64);
                                break;
                            }
                        }
                        if ub <= *best_sav {
                            return;
                        }
                        let (_, g, s) = free[idx];
                        if g <= cap {
                            cur_mask[idx] = true;
                            ks_dfs(
                                free,
                                idx + 1,
                                cap - g,
                                sav + s,
                                cur_mask,
                                best_sav,
                                best_mask,
                                evals,
                                budget,
                                exhausted,
                            );
                            cur_mask[idx] = false;
                        }
                        ks_dfs(
                            free,
                            idx + 1,
                            cap,
                            sav,
                            cur_mask,
                            best_sav,
                            best_mask,
                            evals,
                            budget,
                            exhausted,
                        );
                    }

                    ks_dfs(
                        &free,
                        0,
                        rem_cap,
                        0.0,
                        &mut cur_mask,
                        &mut best_sav,
                        &mut best_mask,
                        evals,
                        budget,
                        exhausted,
                    );
                    for (fi, &(ei, growth, saving)) in free.iter().enumerate() {
                        if best_mask[fi] {
                            choice[ei] = true;
                            cur_sz += growth;
                            cur_q -= saving;
                        }
                    }
                }
            }

            eff_size.insert(u, cur_sz);
            eff_q.insert(u, cur_q);
        }
        Some(choice)
    };

    // Enumerate dead/alive subsets of non-root callees (`choice_nodes`).
    // Cap exact enumeration at 16 non-root callees (beyond that, greedy+polishing within budget).
    let mut dead_set: DetHashSet<usize> = det_set();
    #[allow(clippy::too_many_arguments)]
    fn liveness_dfs<F1, F2>(
        choice_nodes: &[usize],
        idx: usize,
        dead_set: &mut DetHashSet<usize>,
        solve_for_liveness: &F1,
        eval_plan: &F2,
        best: &mut Vec<bool>,
        best_obj: &mut f64,
        best_inlined: &mut usize,
        evals: &mut usize,
        budget: usize,
        exhausted: &mut bool,
    ) where
        F1: Fn(&DetHashSet<usize>, &mut usize, &mut bool) -> Option<Vec<bool>>,
        F2: Fn(&[bool]) -> Option<(f64, usize)>,
    {
        if *evals >= budget {
            *exhausted = true;
            return;
        }
        if idx == choice_nodes.len() {
            *evals += 1;
            if let Some(cand) = solve_for_liveness(dead_set, evals, exhausted)
                && let Some((obj, cnt)) = eval_plan(&cand)
                && (obj < *best_obj || (obj == *best_obj && cnt < *best_inlined))
            {
                *best_obj = obj;
                *best_inlined = cnt;
                *best = cand;
            }
            return;
        }
        let u = choice_nodes[idx];
        // Branch 1: try killing callee `u` (inlining all its call sites).
        dead_set.insert(u);
        liveness_dfs(
            choice_nodes,
            idx + 1,
            dead_set,
            solve_for_liveness,
            eval_plan,
            best,
            best_obj,
            best_inlined,
            evals,
            budget,
            exhausted,
        );
        dead_set.remove(&u);
        // Branch 2: keep callee `u` alive.
        liveness_dfs(
            choice_nodes,
            idx + 1,
            dead_set,
            solve_for_liveness,
            eval_plan,
            best,
            best_obj,
            best_inlined,
            evals,
            budget,
            exhausted,
        );
    }

    if choice_nodes.len() <= 14 {
        liveness_dfs(
            &choice_nodes,
            0,
            &mut dead_set,
            &solve_for_liveness,
            &eval_plan,
            &mut best,
            &mut best_obj,
            &mut best_inlined,
            &mut evals,
            budget,
            &mut exhausted,
        );
    } else {
        exhausted = true;
        if let Some(cand) = solve_for_liveness(&dead_set, &mut evals, &mut exhausted)
            && let Some((obj, cnt)) = eval_plan(&cand)
            && (obj < best_obj || (obj == best_obj && cnt < best_inlined))
        {
            best = cand;
        }
    }

    let pairs = edges
        .iter()
        .enumerate()
        .map(|(i, e)| {
            (
                (
                    m.functions[e.caller].name.clone(),
                    m.functions[e.callee].name.clone(),
                ),
                best[i],
            )
        })
        .collect();
    (pairs, !exhausted, evals)
}

// ---------------------------------------------------------------------------
// SSA-Preserving Function Inliner (`inline_into`)
// ---------------------------------------------------------------------------

/// Reports whether `func` contains any direct recursive call to itself.
fn calls_itself(func: &Function) -> bool {
    func.blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.op == Opcode::Call && i.target == func.name))
}

/// Inlines planned callees into `caller` using immutable callee snapshots.
/// Returns the number of call sites inlined.
pub fn inline_into(
    caller: &mut Function,
    callees: &DetHashMap<String, Function>,
    plan: &BTreeMap<(String, String), bool>,
    rep: &mut Report,
) -> usize {
    let mut inlined_total = 0usize;
    let mut site_counter = 0usize;

    loop {
        // Find the first call site approved by `plan` (and within caller cap).
        let caller_sz = inst_count(caller);
        if caller_sz > INLINE_CALLER_CAP {
            break;
        }
        let mut found: Option<(usize, usize, String)> = None;
        for (bi, b) in caller.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if inst.op == Opcode::Call
                    && inst.target != caller.name
                    && !inst.target.starts_with("hi%region%")
                    && !inst.target.starts_with("hi%evac%")
                    && plan
                        .get(&(caller.name.clone(), inst.target.clone()))
                        .copied()
                        .unwrap_or(false)
                    && let Some(callee) = callees.get(&inst.target)
                    && !callee.blocks.is_empty()
                    && !calls_itself(callee)
                    && caller_sz + inst_count(callee) <= INLINE_CALLER_CAP
                {
                    found = Some((bi, ii, inst.target.clone()));
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let Some((call_bi, call_ii, callee_name)) = found else {
            break;
        };
        let callee = &callees[&callee_name];

        site_counter += 1;
        inline_call_site(caller, call_bi, call_ii, callee, site_counter);
        inlined_total += 1;
        rep.functions_inlined += 1;
    }

    inlined_total
}

pub(crate) fn inline_call_site_public(
    caller: &mut Function,
    call_bi: usize,
    call_ii: usize,
    callee: &Function,
    site_id: usize,
) {
    inline_call_site(caller, call_bi, call_ii, callee, site_id);
}

fn inline_call_site(
    caller: &mut Function,
    call_bi: usize,
    call_ii: usize,
    callee: &Function,
    site_id: usize,
) {
    // Compute fresh VReg base BEFORE draining `tail_insts` or popping `call_inst`
    // so we never collide with `call_inst.dst` or any VReg in `tail_insts`!
    let mut next_reg = max_vreg(caller) + 1;

    let call_inst = caller.blocks[call_bi].insts[call_ii].clone();
    let tail_insts: Vec<Inst> = caller.blocks[call_bi].insts.drain(call_ii + 1..).collect();
    caller.blocks[call_bi].insts.pop(); // remove the OpCall itself
    let orig_term = std::mem::take(&mut caller.blocks[call_bi].term);
    let orig_label = caller.blocks[call_bi].label.clone();

    // Generate collision-free prefix for cloned callee block labels & continuation block.
    let mut used_labels: DetHashSet<String> =
        caller.blocks.iter().map(|b| b.label.clone()).collect();
    let mut mk_label = |base: &str| -> String {
        let mut cand = format!("inl{site_id}_{base}");
        let mut k = 1usize;
        while !used_labels.insert(cand.clone()) {
            cand = format!("inl{site_id}_{base}_{k}");
            k += 1;
        }
        cand
    };

    let cont_label = mk_label("cont");
    let mut reg_map: DetHashMap<u32, Value> = det_map();

    // Map callee VRegs: LoadParam maps directly to call argument, all others get fresh VRegs.
    for b in &callee.blocks {
        for inst in &b.insts {
            if let Value::VReg(id) = inst.dst {
                if inst.op == Opcode::LoadParam
                    && let Value::Imm(idx) = inst.b
                    && let Some(&arg_v) = call_inst.args.get(idx as usize)
                {
                    reg_map.insert(id, arg_v);
                } else {
                    let fresh = Value::VReg(next_reg);
                    next_reg += 1;
                    reg_map.insert(id, fresh);
                }
            }
        }
    }

    let mut label_map: DetHashMap<String, String> = det_map();
    for b in &callee.blocks {
        label_map.insert(b.label.clone(), mk_label(&b.label));
    }

    // Record inline debug scope and preserve transitive callee inline scopes + arg bindings!
    let scope_idx = (caller.inlines.len() + 1) as i32;
    let inl_params: Vec<crate::types::DebugParam> = callee
        .src
        .params
        .iter()
        .enumerate()
        .map(|(i, pname)| crate::types::DebugParam {
            name: pname.clone(),
            location: call_inst.args.get(i).copied().unwrap_or(Value::None),
            class: callee.param_class(i as u64),
        })
        .collect();
    caller.inlines.push(InlineScope {
        callee: callee.name.clone(),
        call_span: call_inst.pos,
        decl_span: callee.src.span,
        parent: call_inst.scope,
        params: inl_params,
    });
    let nested_base = caller.inlines.len() as i32;
    for sub in &callee.inlines {
        let mut sub_params = sub.params.clone();
        for p in &mut sub_params {
            if let Value::VReg(id) = p.location
                && let Some(&mapped) = reg_map.get(&id)
            {
                p.location = mapped;
            }
        }
        caller.inlines.push(InlineScope {
            callee: sub.callee.clone(),
            call_span: sub.call_span,
            decl_span: sub.decl_span,
            parent: if sub.parent <= 0 {
                scope_idx
            } else {
                nested_base + sub.parent
            },
            params: sub_params,
        });
    }

    let remap_val = |v: &mut Value| {
        if let Value::VReg(id) = *v
            && let Some(&mapped) = reg_map.get(&id)
        {
            *v = mapped;
        }
    };

    let mut cloned_blocks = Vec::with_capacity(callee.blocks.len());
    let mut return_vals: Vec<PhiArg> = Vec::new();

    for cb in &callee.blocks {
        let new_lbl = label_map[&cb.label].clone();
        let mut nb = Block {
            label: new_lbl.clone(),
            insts: Vec::with_capacity(cb.insts.len()),
            term: cb.term.clone(),
            cold: cb.cold || caller.blocks[call_bi].cold,
            hot: cb.hot || caller.blocks[call_bi].hot,
        };
        for inst in &cb.insts {
            if inst.op == Opcode::LoadParam {
                continue;
            }
            let mut ci = inst.clone();
            if let Value::VReg(id) = ci.dst
                && let Some(&mapped) = reg_map.get(&id)
            {
                ci.dst = mapped;
            }
            for_each_use_mut(&mut ci, remap_val);
            if ci.op == Opcode::Phi
                && let Some(phi) = ci.phi.as_deref_mut()
            {
                for arg in phi.iter_mut() {
                    if let Some(ml) = label_map.get(&arg.pred) {
                        arg.pred = ml.clone();
                    }
                }
            }
            if ci.scope == 0 {
                ci.scope = scope_idx;
            } else if ci.scope > 0 {
                ci.scope += nested_base;
            }
            nb.insts.push(ci);
        }

        for_each_term_use_mut(&mut nb.term, remap_val);
        match nb.term.kind {
            TermKind::Branch => {
                if let Some(ml) = label_map.get(&nb.term.then_label) {
                    nb.term.then_label = ml.clone();
                }
            }
            TermKind::If => {
                if let Some(ml) = label_map.get(&nb.term.then_label) {
                    nb.term.then_label = ml.clone();
                }
                if let Some(ml) = label_map.get(&nb.term.else_label) {
                    nb.term.else_label = ml.clone();
                }
            }
            TermKind::Return => {
                return_vals.push(PhiArg {
                    pred: new_lbl,
                    value: nb.term.value,
                });
                nb.term = Term::branch(cont_label.clone());
            }
            TermKind::Exit => {}
        }
        cloned_blocks.push(nb);
    }

    // Wire caller block -> cloned callee entry.
    let callee_entry_lbl = label_map[&callee.blocks[0].label].clone();
    caller.blocks[call_bi].term = Term::branch(callee_entry_lbl);

    // Handle exit-only callees cleanly: if callee has ZERO Return blocks, `cont` is unreachable!
    if return_vals.is_empty() {
        // Prune `orig_label` from successor phis and drop unreachable tail blocks cleanly.
        for (bi, b) in caller.blocks.iter_mut().enumerate() {
            if bi == call_bi {
                continue;
            }
            for inst in &mut b.insts {
                if inst.op == Opcode::Phi
                    && let Some(phi) = inst.phi.as_deref_mut()
                {
                    phi.retain(|arg| arg.pred != orig_label);
                }
            }
        }
        caller.blocks.extend(cloned_blocks);
        crate::cfg::remove_unreachable_blocks(caller);
        return;
    }

    // Build continuation block with result phi (or mov) + remaining caller instructions & original terminator.
    let mut cont = Block {
        label: cont_label.clone(),
        insts: Vec::with_capacity(tail_insts.len() + 1),
        term: orig_term,
        cold: caller.blocks[call_bi].cold,
        hot: caller.blocks[call_bi].hot,
    };
    if call_inst.dst.is_vreg() {
        if return_vals.len() == 1 {
            cont.insts.push(Inst::mov(call_inst.dst, return_vals[0].value));
        } else {
            cont.insts.push(Inst::phi(call_inst.dst, return_vals));
        }
    }
    cont.insts.extend(tail_insts);

    // Rewrite any existing phi args in successor blocks of `orig_label` to point to `cont_label`.
    for (bi, b) in caller.blocks.iter_mut().enumerate() {
        if bi == call_bi {
            continue;
        }
        for inst in &mut b.insts {
            if inst.op == Opcode::Phi
                && let Some(phi) = inst.phi.as_deref_mut()
            {
                for arg in phi.iter_mut() {
                    if arg.pred == orig_label {
                        arg.pred = cont_label.clone();
                    }
                }
            }
        }
    }

    caller.blocks.extend(cloned_blocks);
    caller.blocks.push(cont);
}
