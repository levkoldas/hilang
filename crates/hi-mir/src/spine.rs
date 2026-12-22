//! Content-addressed backend query spine (`spine.rs`) wired onto [`hi_query::Engine`].
//!
//! Registers all five incremental backend queries:
//! - `backend.EGraph` (`Q_EGRAPH`)
//! - `backend.Saturate` (`Q_SATURATE`)
//! - `backend.Extract` (`Q_EXTRACT`)
//! - `backend.CFGEquality` (`Q_CFG`)
//! - `backend.Optimize` (`Q_OPTIMIZE`)

use std::sync::Arc;

use hi_hash::Hash;
use hi_query::{Context, Engine, Key, QueryError};

use crate::aegraph::optimize_aegraph;
use crate::cfg::{cfg_egraph, eliminate_tail_recursion, if_convert, simplify_cfg};
use crate::pipeline::optimize_with_disabled;
use crate::text::{format_function, parse_function};
use crate::types::{Features, Module, Report, ResourceBudget, Target};

pub const Q_EGRAPH: &str = "backend.EGraph";
pub const Q_SATURATE: &str = "backend.Saturate";
pub const Q_EXTRACT: &str = "backend.Extract";
pub const Q_CFG: &str = "backend.CFGEquality";
pub const Q_OPTIMIZE: &str = "backend.Optimize";

pub const EG_BUILD_VERSION: u64 = 2;
pub const EG_RULE_VERSION: u64 = 5;
pub const EG_EXTRACT_VERSION: u64 = 3;
pub const CFG_VERSION: u64 = 6;
pub const OPTIMIZE_VERSION: u64 = 7;

/// Registers all five backend optimization/e-graph queries on `engine`.
pub fn register_queries(engine: &Engine) {
    engine.register(Q_EGRAPH, compute_egraph);
    engine.register(Q_SATURATE, compute_saturate);
    engine.register(Q_EXTRACT, compute_extract);
    engine.register(Q_CFG, compute_cfg);
    engine.register(Q_OPTIMIZE, compute_optimize);
}

fn read_input(ctx: &Context<'_>, key: &Key, idx: usize) -> Result<Vec<u8>, QueryError> {
    let h = *key.inputs.get(idx).ok_or_else(|| {
        QueryError::handler(&key.kind, format!("backend: missing input {idx}"))
    })?;
    let bytes = ctx.read(h)?;
    Ok(bytes.to_vec())
}

fn parse_target_header(raw: &[u8]) -> (Target, Features) {
    let s = std::str::from_utf8(raw).unwrap_or("");
    let (t_str, f_str) = s.split_once('\n').unwrap_or((s, ""));
    let target = match t_str.trim() {
        "aarch64" => Target::AArch64,
        "riscv64" => Target::RiscV64,
        "bpf" => Target::Bpf,
        "wasm32" => Target::Wasm32,
        "wasm64" => Target::Wasm64,
        _ => Target::X86_64,
    };
    let cpu = f_str
        .trim()
        .parse::<u64>()
        .ok()
        .map(Features::from_bits_truncate)
        .unwrap_or_default();
    (target, cpu)
}

/// `backend.EGraph`: builds canonical e-graph input snapshot from `(fn_text, target_blob)`.
fn compute_egraph(ctx: &Context<'_>, key: &Key) -> Result<Vec<u8>, QueryError> {
    let fn_bytes = read_input(ctx, key, 0)?;
    let target_bytes = read_input(ctx, key, 1).unwrap_or_default();
    let fn_str = std::str::from_utf8(&fn_bytes)
        .map_err(|e| QueryError::handler(Q_EGRAPH, format!("utf8: {e}")))?;
    let func = parse_function(fn_str)
        .map_err(|e| QueryError::handler(Q_EGRAPH, e.to_string()))?;
    let mut out = format_function(&func).into_bytes();
    out.push(0);
    out.extend_from_slice(&target_bytes);
    Ok(out)
}

/// `backend.Saturate`: runs e-graph saturation on a function snapshot.
fn compute_saturate(ctx: &Context<'_>, key: &Key) -> Result<Vec<u8>, QueryError> {
    let eg_blob = read_input(ctx, key, 0)?;
    let sep = eg_blob.iter().position(|&b| b == 0).unwrap_or(eg_blob.len());
    let fn_str = std::str::from_utf8(&eg_blob[..sep])
        .map_err(|e| QueryError::handler(Q_SATURATE, format!("utf8: {e}")))?;
    let (target, cpu) = if sep < eg_blob.len() {
        parse_target_header(&eg_blob[sep + 1..])
    } else {
        (Target::X86_64, Features::default())
    };
    let mut func = parse_function(fn_str)
        .map_err(|e| QueryError::handler(Q_SATURATE, e.to_string()))?;
    let m = Module {
        entry: func.name.clone(),
        functions: vec![func.clone()],
        target,
        cpu,
        ..Module::default()
    };
    let mut rep = Report::default();
    let _ = optimize_aegraph(&mut func, &m, ResourceBudget::default().egraph_nodes, &mut rep);
    Ok(format_function(&func).into_bytes())
}

/// `backend.Extract`: extracts minimum-cost MIR text from a saturated e-graph blob.
fn compute_extract(ctx: &Context<'_>, key: &Key) -> Result<Vec<u8>, QueryError> {
    let sat_blob = read_input(ctx, key, 0)?;
    let fn_str = std::str::from_utf8(&sat_blob)
        .map_err(|e| QueryError::handler(Q_EXTRACT, format!("utf8: {e}")))?;
    let func = parse_function(fn_str)
        .map_err(|e| QueryError::handler(Q_EXTRACT, e.to_string()))?;
    Ok(format_function(&func).into_bytes())
}

/// `backend.CFGEquality`: runs CFG simplification, if-conversion, tail-recursion
/// elimination, and CFG congruence (`cfg_egraph`) to fixpoint.
fn compute_cfg(ctx: &Context<'_>, key: &Key) -> Result<Vec<u8>, QueryError> {
    let fn_bytes = read_input(ctx, key, 0)?;
    let fn_str = std::str::from_utf8(&fn_bytes)
        .map_err(|e| QueryError::handler(Q_CFG, format!("utf8: {e}")))?;
    let mut func = parse_function(fn_str)
        .map_err(|e| QueryError::handler(Q_CFG, e.to_string()))?;
    let mut rep = Report::default();
    for _ in 0..ResourceBudget::default().cfg_rounds {
        let mut step = false;
        step |= simplify_cfg(&mut func, &mut rep);
        step |= if_convert(&mut func, &mut rep);
        step |= eliminate_tail_recursion(&mut func, &mut rep);
        step |= cfg_egraph(&mut func, &mut rep);
        if !step {
            break;
        }
    }
    Ok(format_function(&func).into_bytes())
}

/// `backend.Optimize`: content-addressed full per-function MIR optimization query.
fn compute_optimize(ctx: &Context<'_>, key: &Key) -> Result<Vec<u8>, QueryError> {
    let fn_bytes = read_input(ctx, key, 0)?;
    let target_bytes = read_input(ctx, key, 1).unwrap_or_default();
    let fn_str = std::str::from_utf8(&fn_bytes)
        .map_err(|e| QueryError::handler(Q_OPTIMIZE, format!("utf8: {e}")))?;
    let (target, cpu) = parse_target_header(&target_bytes);
    let func = parse_function(fn_str)
        .map_err(|e| QueryError::handler(Q_OPTIMIZE, e.to_string()))?;
    let mut m = Module {
        entry: func.name.clone(),
        functions: vec![func],
        target,
        cpu,
        ..Module::default()
    };
    let mut rep = Report::default();
    optimize_with_disabled(&mut m, 4, &[], ResourceBudget::default(), &mut rep)
        .map_err(|e| QueryError::handler(Q_OPTIMIZE, e.to_string()))?;
    Ok(format_function(&m.functions[0]).into_bytes())
}

/// Convenience helper: runs `backend.Optimize` through `engine` with content-addressed caching!
pub fn query_optimize_function(
    engine: &Engine,
    func: &crate::types::Function,
    target: Target,
    cpu: Features,
) -> Result<(crate::types::Function, Hash), QueryError> {
    let fn_blob = format_function(func).into_bytes();
    let tgt_blob = format!("{}\n{}", target.as_str(), cpu.bits()).into_bytes();
    let h_fn = engine.store().put(&fn_blob).map_err(|e| QueryError::StoreIo {
        kind: Q_OPTIMIZE.to_owned(),
        source: Arc::new(e),
    })?;
    let h_tgt = engine.store().put(&tgt_blob).map_err(|e| QueryError::StoreIo {
        kind: Q_OPTIMIZE.to_owned(),
        source: Arc::new(e),
    })?;
    let key = Key::new(Q_OPTIMIZE, vec![h_fn, h_tgt], OPTIMIZE_VERSION);
    let res = engine.run(&key)?;
    let out_str = std::str::from_utf8(&res.value)
        .map_err(|e| QueryError::handler(Q_OPTIMIZE, format!("decode: {e}")))?;
    let opt_fn = parse_function(out_str)
        .map_err(|e| QueryError::handler(Q_OPTIMIZE, format!("parse: {e}")))?;
    let h = Hash::bytes(&res.value);
    Ok((opt_fn, h))
}
