//! Call purity classification, dominating redundant-call deduplication, and
//! interprocedural call summaries (`call-summary` claim).

use std::collections::BTreeMap;

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use smallvec::SmallVec;

use crate::cfg::{CfgInfo, apply_vreg_subst};
use crate::memssa::ModRef;
use crate::text::{format_function, parse_function};
use crate::types::{
    Function, Module, Opcode, PassValidation, REL_CALL_SUMMARY, Report, STAGE_CALL_SUMMARY, Value,
};

/// Purity classification of a callee for call deduplication & hoisting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CallClass {
    /// Deterministic, terminates, reads no memory, writes no memory, no side effects.
    Pure,
    /// Deterministic, terminates, may read memory, writes no memory, no side effects.
    ReadOnly,
    /// May write memory, allocate, trap, diverge, or perform I/O.
    Impure,
}

/// Returns the set of function names whose calls have no observable side effects
/// and can be removed by DCE when their result is unused.
///
/// Excludes any function whose [`CallSummary`] indicates traps, memory writes,
/// allocations, I/O, or potential divergence (CFG loops or call-graph cycles),
/// as well as any function that calls a non-removable, indirect, or external callee.
pub fn removable_calls(m: &Module) -> DetHashSet<String> {
    let summaries = compute_call_summaries(m);
    let mut by_name: DetHashMap<&str, usize> = det_map();
    for (i, f) in m.functions.iter().enumerate() {
        by_name.insert(f.name.as_str(), i);
    }
    let sccs = crate::inline::call_graph_sccs(m);
    let mut in_call_cycle = vec![false; m.functions.len()];
    for scc in &sccs {
        if scc.len() > 1 {
            for &fi in scc {
                in_call_cycle[fi] = true;
            }
        } else if scc.len() == 1 {
            let fi = scc[0];
            let name = &m.functions[fi].name;
            if m.functions[fi]
                .blocks
                .iter()
                .any(|b| b.insts.iter().any(|i| i.op == Opcode::Call && &i.target == name))
            {
                in_call_cycle[fi] = true;
            }
        }
    }

    let mut removable: DetHashMap<String, bool> = det_map();
    for (fi, f) in m.functions.iter().enumerate() {
        let sum = summaries.get(&f.name).copied().unwrap_or_else(CallSummary::opaque);
        let has_loop = !CfgInfo::reachable(f).is_acyclic();
        let may_diverge = has_loop || in_call_cycle[fi];
        let ok = f.facts.pure
            && !sum.traps
            && !sum.writes_mem
            && !sum.allocates
            && !sum.io
            && !may_diverge;
        removable.insert(f.name.clone(), ok);
    }

    // Propagate non-removability bottom-up across all call edges.
    loop {
        let mut changed = false;
        for f in &m.functions {
            if !removable.get(&f.name).copied().unwrap_or(false) {
                continue;
            }
            let mut bad = false;
            'scan: for b in &f.blocks {
                for inst in &b.insts {
                    if inst.op == Opcode::CallIndirect
                        || (inst.op == Opcode::Call
                            && !removable.get(&inst.target).copied().unwrap_or(false))
                    {
                        bad = true;
                        break 'scan;
                    }
                }
            }
            if bad {
                removable.insert(f.name.clone(), false);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    removable
        .into_iter()
        .filter_map(|(name, ok)| ok.then_some(name))
        .collect()
}

/// Classifies every function in `m` into [`CallClass`].
pub fn classify_calls(
    m: &Module,
    sums: &DetHashMap<String, ModRef>,
) -> DetHashMap<String, CallClass> {
    let mut classes = det_map();
    for f in &m.functions {
        let mr = sums.get(&f.name);
        let cls = if !f.facts.pure || mr.is_none_or(|s| s.writes() || s.allocates) {
            CallClass::Impure
        } else if mr.is_some_and(|s| s.reads) {
            CallClass::ReadOnly
        } else {
            CallClass::Pure
        };
        classes.insert(f.name.clone(), cls);
    }
    classes
}

/// Replaces any pure call dominated by an identical call `(target, args)` with
/// the dominating call's result register.
pub fn eliminate_redundant_calls(
    func: &mut Function,
    classes: &DetHashMap<String, CallClass>,
    rep: &mut Report,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::analyze(func);
    type CallKey = (String, SmallVec<[Value; 4]>);
    type DomCall = (usize, usize, Value);
    let mut seen: DetHashMap<CallKey, DomCall> = det_map();
    let mut subst: DetHashMap<u32, Value> = det_map();
    let mut drop_insts: DetHashSet<(usize, usize)> = det_set();

    for &bi in &cfg.rpo {
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            if inst.op != Opcode::Call {
                continue;
            }
            if classes.get(&inst.target).copied() != Some(CallClass::Pure) {
                continue;
            }
            let Value::VReg(dst) = inst.dst else { continue };
            let key = (inst.target.clone(), inst.args.clone());
            if let Some(&(dbi, dii, dval)) = seen.get(&key)
                && cfg.dominates(dbi, bi)
                && (dbi != bi || dii < ii)
            {
                subst.insert(dst, dval);
                drop_insts.insert((bi, ii));
            } else {
                seen.insert(key, (bi, ii, inst.dst));
            }
        }
    }

    if drop_insts.is_empty() {
        return false;
    }
    let count = drop_insts.len();
    for (bi, b) in func.blocks.iter_mut().enumerate() {
        let mut keep = Vec::with_capacity(b.insts.len());
        for (ii, inst) in b.insts.drain(..).enumerate() {
            if !drop_insts.contains(&(bi, ii)) {
                keep.push(inst);
            }
        }
        b.insts = keep;
    }
    apply_vreg_subst(func, &subst);
    rep.calls_deduplicated += count;
    true
}

/// Call summary flags modeled by translation validators (`hi-vg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CallSummary {
    pub reads_mem: bool,
    pub writes_mem: bool,
    pub allocates: bool,
    pub traps: bool,
    pub io: bool,
}

impl CallSummary {
    pub fn to_bits(self) -> u8 {
        let mut b = 0u8;
        if self.reads_mem { b |= 1 << 0; }
        if self.writes_mem { b |= 1 << 1; }
        if self.allocates { b |= 1 << 2; }
        if self.traps { b |= 1 << 3; }
        if self.io { b |= 1 << 4; }
        b
    }

    pub fn from_bits(b: u8) -> Self {
        Self {
            reads_mem: (b & (1 << 0)) != 0,
            writes_mem: (b & (1 << 1)) != 0,
            allocates: (b & (1 << 2)) != 0,
            traps: (b & (1 << 3)) != 0,
            io: (b & (1 << 4)) != 0,
        }
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            reads_mem: self.reads_mem || other.reads_mem,
            writes_mem: self.writes_mem || other.writes_mem,
            allocates: self.allocates || other.allocates,
            traps: self.traps || other.traps,
            io: self.io || other.io,
        }
    }

    pub fn subsumed_by(self, bound: Self) -> bool {
        (!self.reads_mem || bound.reads_mem)
            && (!self.writes_mem || bound.writes_mem)
            && (!self.allocates || bound.allocates)
            && (!self.traps || bound.traps)
            && (!self.io || bound.io)
    }

    pub fn opaque() -> Self {
        Self {
            reads_mem: true,
            writes_mem: true,
            allocates: true,
            traps: true,
            io: true,
        }
    }
}

/// Deterministic map of function name -> [`CallSummary`].
pub type CallSummaries = BTreeMap<String, CallSummary>;

/// Computes a monotone fixpoint of [`CallSummary`] over `m`.
pub fn compute_call_summaries(m: &Module) -> CallSummaries {
    let mut sums: CallSummaries = BTreeMap::new();
    for f in &m.functions {
        sums.insert(f.name.clone(), CallSummary::default());
    }
    loop {
        let mut changed = false;
        for f in &m.functions {
            let next = local_summary(f, &sums);
            if sums.get(&f.name).copied() != Some(next) {
                sums.insert(f.name.clone(), next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    sums
}

pub fn local_summary(func: &Function, sums: &CallSummaries) -> CallSummary {
    let mut s = CallSummary::default();
    for b in &func.blocks {
        for inst in &b.insts {
            match inst.op {
                Opcode::Load | Opcode::LoadByte | Opcode::HeapMark | Opcode::Argv
                | Opcode::FrameLoad | Opcode::BlockLoad => s.reads_mem = true,
                Opcode::Store | Opcode::StoreByte | Opcode::FrameStore | Opcode::BlockStore => {
                    s.writes_mem = true;
                }
                Opcode::Alloc | Opcode::HeapReset | Opcode::RegionEnter | Opcode::RegionExit
                | Opcode::FreeTop => {
                    s.allocates = true;
                }
                Opcode::AddChecked | Opcode::SubChecked | Opcode::MulChecked => s.traps = true,
                Opcode::Div | Opcode::Mod if !crate::ops::safe_divisor(inst.b) => s.traps = true,
                Opcode::Sys | Opcode::MMIORead | Opcode::MMIOWrite | Opcode::Spawn
                | Opcode::Join | Opcode::Atomic | Opcode::Fence => {
                    s = s.union(CallSummary::opaque());
                }
                Opcode::CallIndirect => s = s.union(CallSummary::opaque()),
                Opcode::Vector => {
                    s.reads_mem = true;
                    if crate::ops::vector_stores(inst) {
                        s.writes_mem = true;
                    }
                }
                Opcode::Call => {
                    let callee = sums
                        .get(&inst.target)
                        .copied()
                        .unwrap_or_else(CallSummary::opaque);
                    s = s.union(callee);
                }
                _ => {}
            }
        }
        if b.term.kind == crate::types::TermKind::Exit {
            s.traps = true;
        }
    }
    s
}

/// Checks that every function in `m` respects its claimed summary in `sums`.
pub fn check_call_summaries(m: &Module, sums: &CallSummaries) -> Result<(), crate::types::MirError> {
    for f in &m.functions {
        let actual = local_summary(f, sums);
        let claimed = sums.get(&f.name).copied().unwrap_or_default();
        if !actual.subsumed_by(claimed) {
            return Err(crate::types::MirError::msg(format!(
                "backend: call-summary: {} exceeds claimed summary",
                f.name
            )));
        }
    }
    Ok(())
}

/// Emits `call-summary` validation records for every function in `m`.
pub fn record_call_summaries(m: &Module, sums: &CallSummaries, rep: &mut Report) {
    let mut table = String::new();
    for (name, s) in sums {
        table.push_str(name);
        table.push('=');
        table.push_str(&s.to_bits().to_string());
        table.push('\n');
    }
    for f in &m.functions {
        let h = f.hash();
        let text = format_function(f);
        let mut payload = Vec::with_capacity(table.len() + text.len() + 1);
        payload.extend_from_slice(table.as_bytes());
        payload.push(0);
        payload.extend_from_slice(text.as_bytes());
        let mut v = PassValidation::new(STAGE_CALL_SUMMARY, &f.name, h, h);
        v.add_claim(REL_CALL_SUMMARY, Some(payload));
        rep.validation.push(v);
    }
}

/// Independent re-checker for `"call-summary"` claims (`claim_checkers()`).
pub fn check_call_summary_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), hi_cert::CertError> {
    let sep = payload
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| hi_cert::CertError::External("call-summary: malformed payload".into()))?;
    let table_s = std::str::from_utf8(&payload[..sep])
        .map_err(|_| hi_cert::CertError::External("call-summary: bad utf8".into()))?;
    let fn_s = std::str::from_utf8(&payload[sep + 1..])
        .map_err(|_| hi_cert::CertError::External("call-summary: bad utf8".into()))?;
    let mut sums = CallSummaries::new();
    for line in table_s.lines() {
        if line.is_empty() {
            continue;
        }
        let (name, bits_s) = line
            .split_once('=')
            .ok_or_else(|| hi_cert::CertError::External("call-summary: bad table entry".into()))?;
        let bits: u8 = bits_s
            .parse()
            .map_err(|_| hi_cert::CertError::External("call-summary: bad bits".into()))?;
        sums.insert(name.to_owned(), CallSummary::from_bits(bits));
    }
    let func = parse_function(fn_s)
        .map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    let h = func.hash();
    if !before_hash.is_zero() && h != before_hash {
        return Err(hi_cert::CertError::External(
            "call-summary: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && h != after_hash {
        return Err(hi_cert::CertError::External(
            "call-summary: after hash mismatch".into(),
        ));
    }
    let actual = local_summary(&func, &sums);
    let claimed = sums.get(&func.name).copied().unwrap_or_default();
    if !actual.subsumed_by(claimed) {
        return Err(hi_cert::CertError::External(format!(
            "call-summary: {} violates summary",
            func.name
        )));
    }
    Ok(())
}
