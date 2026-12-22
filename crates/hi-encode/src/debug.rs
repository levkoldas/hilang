//! DWARF 5 parameter location lists (`ParamDebug` / `LocRange`), inline
//! subroutine ranges & bindings (`InlineDebug`), and per-instruction `.eh_frame`
//! call-frame unwind tables (`FuncCfi` / `CfiRule`) across x86-64, AArch64,
//! and RISC-V 64.
//!
//! Ported from Go `internal/backend/debug.go` to populate `hi_mir::DebugInfoExt`.

use std::collections::{BTreeMap, HashMap};

use hi_mir::{
    CfiRule, DebugInfoExt, FuncCfi, FuncMap, Function, InlineDebug, LineEntry, LocRange, Module,
    Object, Opcode, ParamDebug, RegFile, Target, Value, reg_file_of,
};
use iced_x86::{Mnemonic, OpKind, Register};

use crate::decode::{decode_aarch64, decode_riscv64, decode_x86_64};

/// DWARF return-address register numbers on native targets.
pub const X86_DWARF_RA: u32 = 16;
pub const ARM_DWARF_RA: u32 = 30;
pub const RV_DWARF_RA: u32 = 1;

/// Maps an internal HILANG register color to its DWARF 5 register number.
pub const fn dwarf_reg(target: Target, color: u32) -> u32 {
    match target {
        Target::X86_64 => match color {
            0 => 0,                  // rax
            1 => 2,                  // rcx -> DWARF 2
            2 => 1,                  // rdx -> DWARF 1
            3 => 3,                  // rbx
            4 => 7,                  // rsp -> DWARF 7
            5 => 6,                  // rbp -> DWARF 6
            6 => 4,                  // rsi -> DWARF 4
            7 => 5,                  // rdi -> DWARF 5
            8..=15 => color,         // r8..r15
            16..=31 => color + 1,    // xmm0..xmm15 -> DWARF 17..32
            other => other,
        },
        Target::AArch64 => {
            if color >= 32 && color < 64 {
                color + 32 // v0..v31 -> DWARF 64..95
            } else {
                color // x0..x30 -> 0..30, sp -> 31
            }
        }
        Target::RiscV64 => color, // x0..x31 -> 0..31, f0..f31 -> 32..63
        _ => color,
    }
}

/// Builds complete [`DebugInfoExt`] (multi-range parameter locations, inline
/// subroutine ranges + bindings, and per-instruction `.eh_frame` CFI rows) for
/// an encoded [`Object`] and its source LIR [`Module`].
pub fn build_debug_info_ext(m: &Module, obj: &Object) -> DebugInfoExt {
    let mut ext = DebugInfoExt {
        base: obj.debug.clone(),
        param_ranges: BTreeMap::new(),
        inline_ranges: BTreeMap::new(),
        cfi: Vec::new(),
    };

    if !matches!(
        obj.target,
        Target::X86_64 | Target::AArch64 | Target::RiscV64
    ) {
        return ext;
    }

    let rf = reg_file_of(m);
    let fn_by_name: HashMap<&str, &Function> =
        m.functions.iter().map(|f| (f.name.as_str(), f)).collect();

    for fm in &obj.funcs {
        let Some(&func) = fn_by_name.get(fm.name.as_str()) else {
            continue;
        };
        let is_entry = !m.entry.is_empty() && func.name == m.entry;

        // 1. Per-instruction `.eh_frame` CFI rules
        let cfi = build_func_cfi(obj.target, &obj.text, fm);
        ext.cfi.push(cfi);

        // 2. Function-local line rows for inline ranges
        let fn_lines: Vec<LineEntry> = obj
            .debug
            .lines
            .iter()
            .copied()
            .filter(|l| l.offset >= fm.offset && l.offset < fm.offset + fm.size)
            .collect();

        // 3. Multi-range DWARF 5 parameter location lists (MIR register colors)
        let params = build_param_ranges(obj.target, &obj.text, fm, func, rf, is_entry);
        if !params.is_empty() {
            ext.param_ranges.insert(fm.name.clone(), params.clone());
        }

        // 4. Inline subroutine ranges and inline parameter bindings
        let (inlines, scope_orig_indices) = build_inline_ranges_with_indices(func, &fn_lines, fm);
        if !inlines.is_empty() {
            let fn_end = fm.offset + fm.size;
            for (idx, (inl, &orig_k)) in inlines.iter().zip(&scope_orig_indices).enumerate() {
                let sc = &func.inlines[orig_k];
                let mut bound = Vec::new();
                for p in &sc.params {
                    if p.location.is_none() {
                        continue;
                    }
                    let live = match p.location {
                        Value::Imm(_) => inl.ranges.clone(),
                        Value::VReg(_) | Value::StackSlot(_) => {
                            let scope_start = inl.ranges.first().map_or(fm.offset, |r| r.0);
                            let end_live = find_param_live_end(
                                obj.target,
                                &obj.text,
                                scope_start,
                                fn_end,
                                p.location,
                                rf,
                            );
                            if end_live > scope_start {
                                vec![(scope_start, end_live)]
                            } else {
                                inl.ranges.clone()
                            }
                        }
                        Value::None => Vec::new(),
                    };
                    let bp = bind_inline_param(
                        &p.name,
                        p.class,
                        p.location,
                        &live,
                        &inl.ranges,
                    );
                    if !bp.ranges.is_empty() {
                        bound.push(bp);
                    }
                }
                if !bound.is_empty() {
                    ext.param_ranges
                        .insert(format!("{}#{idx}", fm.name), bound);
                }
            }
            ext.inline_ranges.insert(fm.name.clone(), inlines);
        }
    }

    ext
}

/// Computes per-instruction `.eh_frame` [`FuncCfi`] unwind rules by decoding the
/// emitted machine code of `fm` and tracking stack adjustments & callee saves.
pub fn build_func_cfi(target: Target, text: &[u8], fm: &FuncMap) -> FuncCfi {
    let start = fm.offset;
    let end = fm.offset.saturating_add(fm.size).min(text.len());
    let mut rules = Vec::new();
    let mut max_frame = 0usize;

    match target {
        Target::X86_64 => {
            // CfiRule stores MIR register colors (hi-codegen converts to DWARF reg nums).
            // CIE already establishes CFA = RSP + 8 and RA (r16) at CFA - 8.
            let mut cfa_off: i64 = 8;
            let mut saved: Vec<(u32, i64)> = Vec::new();
            rules.push(CfiRule {
                offset: 0,
                cfa_reg: 4, // MIR color 4 = RSP
                cfa_offset: cfa_off,
                saved_regs: saved.clone(),
            });
            if let Ok(insts) = decode_x86_64(text, start, end) {
                let mut in_probe_loop = false;
                for mi in &insts {
                    let rel_after = mi.at - start + mi.size;
                    let mn = mi.insn.mnemonic();
                    match mn {
                        Mnemonic::Push if mi.insn.op0_kind() == OpKind::Register => {
                            if let Some(c) = x86_gpr_color(mi.insn.op0_register()) {
                                cfa_off += 8;
                                saved.push((c, -cfa_off));
                                max_frame = max_frame.max((cfa_off - 8).max(0) as usize);
                                rules.push(CfiRule {
                                    offset: rel_after,
                                    cfa_reg: 4,
                                    cfa_offset: cfa_off,
                                    saved_regs: saved.clone(),
                                });
                            }
                        }
                        Mnemonic::Sub
                            if mi.insn.op0_kind() == OpKind::Register
                                && mi.insn.op0_register() == Register::RSP =>
                        {
                            if let Some(imm) = iced_imm_val(&mi.insn, 1) {
                                // Only track prologue frame allocation (not repeated probe-loop iterations)
                                if imm == 4096 && in_probe_loop {
                                    continue;
                                }
                                if imm == 4096 {
                                    in_probe_loop = true;
                                }
                                cfa_off += imm as i64;
                                max_frame = max_frame.max((cfa_off - 8).max(0) as usize);
                                rules.push(CfiRule {
                                    offset: rel_after,
                                    cfa_reg: 4,
                                    cfa_offset: cfa_off,
                                    saved_regs: saved.clone(),
                                });
                            }
                        }
                        Mnemonic::Add
                            if mi.insn.op0_kind() == OpKind::Register
                                && mi.insn.op0_register() == Register::RSP =>
                        {
                            if let Some(imm) = iced_imm_val(&mi.insn, 1) {
                                cfa_off = (cfa_off - imm as i64).max(8);
                                rules.push(CfiRule {
                                    offset: rel_after,
                                    cfa_reg: 4,
                                    cfa_offset: cfa_off,
                                    saved_regs: saved.clone(),
                                });
                            }
                        }
                        Mnemonic::Pop if mi.insn.op0_kind() == OpKind::Register => {
                            if let Some(c) = x86_gpr_color(mi.insn.op0_register()) {
                                saved.retain(|&(r, _)| r != c);
                                cfa_off = (cfa_off - 8).max(8);
                                rules.push(CfiRule {
                                    offset: rel_after,
                                    cfa_reg: 4,
                                    cfa_offset: cfa_off,
                                    saved_regs: saved.clone(),
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Target::AArch64 => {
            let mut cfa_off: i64 = 0;
            let mut saved: Vec<(u32, i64)> = Vec::new();
            rules.push(CfiRule {
                offset: 0,
                cfa_reg: 31, // SP
                cfa_offset: 0,
                saved_regs: Vec::new(),
            });
            if let Ok(insts) = decode_aarch64(text, start, end) {
                for mi in &insts {
                    let w = mi.word;
                    let rel_after = mi.at - start + 4;
                    let rn = (w >> 5) & 31;
                    // sub sp, sp, #imm12 (, lsl #12)
                    if (w & 0xff80_03ff) == 0xd100_03ff {
                        let sh = (w >> 22) & 1;
                        let imm = ((w >> 10) & 0xfff) as i64;
                        let delta = if sh != 0 { imm << 12 } else { imm };
                        cfa_off += delta;
                        max_frame = max_frame.max(cfa_off as usize);
                        rules.push(CfiRule {
                            offset: rel_after,
                            cfa_reg: 31,
                            cfa_offset: cfa_off,
                            saved_regs: saved.clone(),
                        });
                    } else if (w & 0xff80_03ff) == 0x9100_03ff {
                        // add sp, sp, #imm12 (, lsl #12)
                        let sh = (w >> 22) & 1;
                        let imm = ((w >> 10) & 0xfff) as i64;
                        let delta = if sh != 0 { imm << 12 } else { imm };
                        cfa_off = (cfa_off - delta).max(0);
                        rules.push(CfiRule {
                            offset: rel_after,
                            cfa_reg: 31,
                            cfa_offset: cfa_off,
                            saved_regs: saved.clone(),
                        });
                    } else if rn == 31
                        && ((w & 0xffc0_0000) == 0xa900_0000 || (w & 0xffc0_0000) == 0x6d00_0000)
                    {
                        // stp Rt1, Rt2, [sp, #off]
                        let is_fp = (w & 0xffc0_0000) == 0x6d00_0000;
                        let rt1 = (w & 31) + if is_fp { 32 } else { 0 };
                        let rt2 = ((w >> 10) & 31) + if is_fp { 32 } else { 0 };
                        let imm7 = (((w >> 15) & 0x7f) as i8 as i64) * 8;
                        saved.push((rt1, imm7 - cfa_off));
                        saved.push((rt2, imm7 + 8 - cfa_off));
                        rules.push(CfiRule {
                            offset: rel_after,
                            cfa_reg: 31,
                            cfa_offset: cfa_off,
                            saved_regs: saved.clone(),
                        });
                    } else if rn == 31
                        && ((w & 0xffc0_0000) == 0xf900_0000 || (w & 0xffc0_0000) == 0xfd00_0000)
                    {
                        let is_fp = (w & 0xffc0_0000) == 0xfd00_0000;
                        let rt = (w & 31) + if is_fp { 32 } else { 0 };
                        let off = (((w >> 10) & 0xfff) as i64) * 8;
                        if rt != 31 {
                            // Ignore `str xzr, [sp]` stack probes
                            saved.push((rt, off - cfa_off));
                            rules.push(CfiRule {
                                offset: rel_after,
                                cfa_reg: 31,
                                cfa_offset: cfa_off,
                                saved_regs: saved.clone(),
                            });
                        }
                    }
                }
            }
        }
        Target::RiscV64 => {
            let mut cfa_off: i64 = 0;
            let mut saved: Vec<(u32, i64)> = Vec::new();
            rules.push(CfiRule {
                offset: 0,
                cfa_reg: 2, // SP
                cfa_offset: 0,
                saved_regs: Vec::new(),
            });
            if let Ok(insts) = decode_riscv64(text, start, end) {
                for mi in &insts {
                    let w = mi.word;
                    let rel_after = mi.at - start + 4;
                    let op = w & 0x7f;
                    let rd = (w >> 7) & 31;
                    let f3 = (w >> 12) & 7;
                    let rs1 = (w >> 15) & 31;
                    let rs2 = (w >> 20) & 31;
                    if op == 0x13 && rd == 2 && rs1 == 2 && f3 == 0 {
                        // addi sp, sp, imm
                        let imm = ((w as i32) >> 20) as i64;
                        cfa_off = (cfa_off - imm).max(0);
                        max_frame = max_frame.max(cfa_off as usize);
                        rules.push(CfiRule {
                            offset: rel_after,
                            cfa_reg: 2,
                            cfa_offset: cfa_off,
                            saved_regs: saved.clone(),
                        });
                    } else if (op == 0x23 || op == 0x27) && rs1 == 2 && f3 == 3 {
                        // sd / fsd rs2, off(sp)
                        let raw = (((w >> 25) << 5) | ((w >> 7) & 31)) as i32;
                        let off = ((raw << 20) >> 20) as i64;
                        let r = if op == 0x27 { rs2 + 32 } else { rs2 };
                        if r != 0 {
                            saved.push((r, off - cfa_off));
                            rules.push(CfiRule {
                                offset: rel_after,
                                cfa_reg: 2,
                                cfa_offset: cfa_off,
                                saved_regs: saved.clone(),
                            });
                        }
                    }
                }
            }
        }
        _ => {}
    }

    FuncCfi {
        name: fm.name.clone(),
        start: fm.offset,
        size: fm.size,
        frame_size: max_frame,
        rules,
    }
}

/// Builds multi-range DWARF 5 parameter location lists (`ParamDebug`) for `func`.
/// Tracks each parameter from its ABI entry location through prologue setup and
/// register/slot copies until overwritten or clobbered.
pub fn build_param_ranges(
    target: Target,
    text: &[u8],
    fm: &FuncMap,
    func: &Function,
    rf: &RegFile,
    is_entry: bool,
) -> Vec<ParamDebug> {
    if func.params.is_empty() && func.src.params.is_empty() {
        return Vec::new();
    }
    let param_count = func.src.params.len().max(func.params.len());
    let sig = func.signature();
    let abi_locs = rf.arg_locs(&sig);

    // Collect `LoadParam` destinations from entry block.
    let mut lp_dst: HashMap<usize, Value> = HashMap::new();
    if let Some(entry_blk) = func.blocks.first() {
        for inst in &entry_blk.insts {
            if inst.op != Opcode::LoadParam {
                break;
            }
            if let Some(idx) = inst.b.as_imm() {
                lp_dst.insert(idx as usize, inst.dst);
            }
        }
    }

    let fn_start = fm.offset;
    let fn_end = fm.offset + fm.size;
    let prologue_end = estimate_prologue_end(target, text, fn_start, fn_end);

    let mut out = Vec::with_capacity(param_count);
    for i in 0..param_count {
        let name = func
            .src
            .params
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("arg{i}"));
        let class = func.param_class(i as u64);
        let mut ranges: Vec<LocRange> = Vec::new();

        let abi_val = if !is_entry
            && let Some(&loc) = abi_locs.get(i)
        {
            if loc >= 0 {
                Value::VReg(loc as u32)
            } else {
                Value::StackSlot(((-1 - loc) as u32) * 8)
            }
        } else {
            Value::None
        };

        let alloc_val = match lp_dst.get(&i).copied() {
            Some(Value::VReg(c)) => Value::VReg(c),
            Some(other) => other,
            None => abi_val,
        };

        let copy_end = if !abi_val.is_none() && !alloc_val.is_none() && alloc_val != abi_val {
            find_param_copy_end(target, text, prologue_end, fn_end, alloc_val)
                .unwrap_or(prologue_end)
        } else {
            prologue_end
        };

        if !abi_val.is_none() && copy_end > fn_start {
            push_loc_range(&mut ranges, fn_start, copy_end, abi_val);
        }

        if !alloc_val.is_none() && fn_end > copy_end {
            // Walk decoded instructions after the LoadParam copy to track overwrites/clobbers.
            let end_of_live =
                find_param_live_end(target, text, copy_end, fn_end, alloc_val, rf);
            if end_of_live > copy_end {
                push_loc_range(&mut ranges, copy_end, end_of_live, alloc_val);
            } else {
                // Always provide at least a 1-byte range if immediately overwritten.
                push_loc_range(
                    &mut ranges,
                    copy_end,
                    (copy_end + 1).min(fn_end),
                    alloc_val,
                );
            }
        }

        out.push(ParamDebug {
            name,
            class,
            ranges,
        });
    }
    out
}

/// Computes multi-range inlined subroutine debug spans from `func.inlines` and
/// the function's line table (ported from Go `inlineDebug`).
pub fn build_inline_ranges(
    func: &Function,
    lines: &[LineEntry],
    fm: &FuncMap,
) -> Vec<InlineDebug> {
    build_inline_ranges_with_indices(func, lines, fm).0
}

fn build_inline_ranges_with_indices(
    func: &Function,
    lines: &[LineEntry],
    fm: &FuncMap,
) -> (Vec<InlineDebug>, Vec<usize>) {
    if func.inlines.is_empty() || lines.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let fn_end = fm.offset + fm.size;
    let mut scope_ranges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); func.inlines.len()];

    for (k, row) in lines.iter().enumerate() {
        let end = if k + 1 < lines.len() {
            lines[k + 1].offset.min(fn_end)
        } else {
            fn_end
        };
        if end <= row.offset {
            continue;
        }
        let mut s = row.scope;
        let mut guard = 0usize;
        while s > 0 && (s as usize) <= func.inlines.len() && guard <= func.inlines.len() {
            guard += 1;
            let idx = (s - 1) as usize;
            let rs = &mut scope_ranges[idx];
            if let Some(last) = rs.last_mut()
                && last.1 == row.offset
            {
                last.1 = end;
            } else {
                rs.push((row.offset, end));
            }
            s = func.inlines[idx].parent;
        }
    }

    let mut remap = vec![-1i32; func.inlines.len()];
    let mut out = Vec::new();
    let mut orig_indices = Vec::new();
    for (k, sc) in func.inlines.iter().enumerate() {
        if scope_ranges[k].is_empty() {
            continue;
        }
        let parent = if sc.parent > 0 && (sc.parent as usize) <= remap.len() {
            remap[(sc.parent - 1) as usize]
        } else {
            -1
        };
        remap[k] = out.len() as i32;
        out.push(InlineDebug {
            callee: sc.callee.clone(),
            call_span: sc.call_span,
            decl_span: sc.decl_span,
            parent,
            ranges: std::mem::take(&mut scope_ranges[k]),
        });
        orig_indices.push(k);
    }
    (out, orig_indices)
}

/// Intersects two sorted, disjoint `[start, end)` range lists (ported from Go `intersectRanges`).
pub fn intersect_ranges(a: &[(usize, usize)], b: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo < hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Computes inline parameter bindings by intersecting a parameter's live ranges
/// with an inlined call's code ranges.
pub fn bind_inline_param(
    name: impl Into<String>,
    class: hi_mir::Class,
    location: Value,
    live: &[(usize, usize)],
    scope: &[(usize, usize)],
) -> ParamDebug {
    let held = match location {
        Value::Imm(_) => scope.to_vec(),
        Value::VReg(_) | Value::StackSlot(_) => intersect_ranges(live, scope),
        Value::None => Vec::new(),
    };
    ParamDebug {
        name: name.into(),
        class,
        ranges: held
            .into_iter()
            .map(|(start, end)| LocRange {
                start,
                end,
                location,
            })
            .collect(),
    }
}

fn push_loc_range(ranges: &mut Vec<LocRange>, start: usize, end: usize, location: Value) {
    if end <= start {
        return;
    }
    if let Some(last) = ranges.last_mut()
        && last.end == start
        && last.location == location
    {
        last.end = end;
        return;
    }
    ranges.push(LocRange {
        start,
        end,
        location,
    });
}

fn estimate_prologue_end(target: Target, text: &[u8], start: usize, end: usize) -> usize {
    match target {
        Target::X86_64 => {
            let Ok(insts) = decode_x86_64(text, start, end) else {
                return start;
            };
            let mut cur = start;
            for mi in &insts {
                let mn = mi.insn.mnemonic();
                if matches!(mn, Mnemonic::Endbr64 | Mnemonic::Push)
                    || (mn == Mnemonic::Sub
                        && mi.insn.op0_kind() == OpKind::Register
                        && mi.insn.op0_register() == Register::RSP)
                {
                    cur = mi.at + mi.size;
                } else {
                    break;
                }
            }
            cur
        }
        Target::AArch64 => {
            let Ok(insts) = decode_aarch64(text, start, end) else {
                return start;
            };
            let mut cur = start;
            for mi in &insts {
                let w = mi.word;
                let rn = (w >> 5) & 31;
                if (w & 0xff80_03ff) == 0xd100_03ff
                    || (rn == 31
                        && matches!(
                            w & 0xffc0_0000,
                            0xa900_0000 | 0x6d00_0000 | 0xf900_0000 | 0xfd00_0000
                        ))
                {
                    cur = mi.at + 4;
                } else {
                    break;
                }
            }
            cur
        }
        Target::RiscV64 => {
            let Ok(insts) = decode_riscv64(text, start, end) else {
                return start;
            };
            let mut cur = start;
            for mi in &insts {
                let w = mi.word;
                let op = w & 0x7f;
                let rd = (w >> 7) & 31;
                let rs1 = (w >> 15) & 31;
                let f3 = (w >> 12) & 7;
                if (op == 0x13 && rd == 2 && rs1 == 2 && f3 == 0 && ((w as i32) >> 20) < 0)
                    || ((op == 0x23 || op == 0x27) && rs1 == 2 && f3 == 3)
                {
                    cur = mi.at + 4;
                } else {
                    break;
                }
            }
            cur
        }
        _ => start,
    }
}

fn find_param_copy_end(
    target: Target,
    text: &[u8],
    from: usize,
    end: usize,
    alloc_val: Value,
) -> Option<usize> {
    const MAX_PROLOGUE_MOVES: usize = 24;
    match target {
        Target::X86_64 => {
            let insts = decode_x86_64(text, from, end).ok()?;
            for mi in insts.iter().take(MAX_PROLOGUE_MOVES) {
                if mi.is_call || mi.is_jump {
                    break;
                }
                let mn = mi.insn.mnemonic();
                if matches!(mn, Mnemonic::Mov | Mnemonic::Movsd | Mnemonic::Movapd | Mnemonic::Movq) {
                    match alloc_val {
                        Value::VReg(dst_c)
                            if mi.insn.op0_kind() == OpKind::Register
                                && x86_any_reg_color(mi.insn.op0_register()) == Some(dst_c) =>
                        {
                            return Some(mi.at + mi.size);
                        }
                        Value::StackSlot(_)
                            if mi.insn.op0_kind() == OpKind::Memory
                                && mi.insn.memory_base() == Register::RSP =>
                        {
                            return Some(mi.at + mi.size);
                        }
                        _ => {}
                    }
                }
            }
            None
        }
        Target::AArch64 => {
            let insts = decode_aarch64(text, from, end).ok()?;
            for mi in insts.iter().take(MAX_PROLOGUE_MOVES) {
                if mi.is_branch {
                    break;
                }
                let w = mi.word;
                match alloc_val {
                    Value::VReg(dst_c) if dst_c < 31 && (w & 31) == dst_c => {
                        // mov Xd, Xm (`orr Xd, xzr, Xm`) or ldr Xd, [sp, #...]
                        if (w & 0xffe0_ffe0) == 0xaa00_03e0 || (w & 0xffc0_03e0) == 0xf940_03e0 {
                            return Some(mi.at + 4);
                        }
                    }
                    Value::StackSlot(_) if (w & 0xffc0_03e0) == 0xf900_03e0 => {
                        return Some(mi.at + 4);
                    }
                    _ => {}
                }
            }
            None
        }
        Target::RiscV64 => {
            let insts = decode_riscv64(text, from, end).ok()?;
            for mi in insts.iter().take(MAX_PROLOGUE_MOVES) {
                if mi.is_branch {
                    break;
                }
                let w = mi.word;
                let op = w & 0x7f;
                let rd = (w >> 7) & 31;
                match alloc_val {
                    Value::VReg(dst_c) if dst_c < 32 && rd == dst_c && matches!(op, 0x13 | 0x03) => {
                        return Some(mi.at + 4);
                    }
                    Value::StackSlot(_) if op == 0x23 && ((w >> 15) & 31) == 2 => {
                        return Some(mi.at + 4);
                    }
                    _ => {}
                }
            }
            None
        }
        _ => None,
    }
}

fn find_param_live_end(
    target: Target,
    text: &[u8],
    from: usize,
    end: usize,
    loc: Value,
    rf: &RegFile,
) -> usize {
    let Value::VReg(color) = loc else {
        // Stack slots and immediates remain live until function end.
        return end;
    };
    let is_callee_saved = color < 64 && (rf.callee_saved() & (1u64 << color)) != 0;
    match target {
        Target::X86_64 => {
            let Ok(insts) = decode_x86_64(text, from, end) else {
                return end;
            };
            for mi in &insts {
                if mi.is_call && !is_callee_saved {
                    return mi.at;
                }
                if mi.insn.op_count() > 0
                    && mi.insn.op0_kind() == OpKind::Register
                    && !matches!(
                        mi.insn.mnemonic(),
                        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Ucomisd | Mnemonic::Push
                    )
                    && let Some(c) = x86_any_reg_color(mi.insn.op0_register())
                    && c == color
                {
                    return mi.at;
                }
            }
            end
        }
        Target::AArch64 => {
            let Ok(insts) = decode_aarch64(text, from, end) else {
                return end;
            };
            for mi in &insts {
                if mi.is_call && !is_callee_saved {
                    return mi.at;
                }
                let w = mi.word;
                let rd = w & 31;
                // Check writes to GPR rd (ignoring stores/branches/cmp)
                if !mi.is_branch
                    && w != crate::encode_aarch64::ARM_RET
                    && (w & 0xffc0_0000) != 0xf900_0000
                    && (w & 0xffc0_0000) != 0x3900_0000
                    && rd != 31
                    && rd == color
                {
                    return mi.at;
                }
            }
            end
        }
        Target::RiscV64 => {
            let Ok(insts) = decode_riscv64(text, from, end) else {
                return end;
            };
            for mi in &insts {
                if mi.is_call && !is_callee_saved {
                    return mi.at;
                }
                let w = mi.word;
                let op = w & 0x7f;
                let rd = (w >> 7) & 31;
                // Instructions with rd field (exclude stores 0x23/0x27 and branches 0x63)
                if !matches!(op, 0x23 | 0x27 | 0x63) && rd != 0 && rd == color {
                    return mi.at;
                }
            }
            end
        }
        _ => end,
    }
}

fn x86_gpr_color(r: Register) -> Option<u32> {
    Some(match r {
        Register::RAX | Register::EAX | Register::AX | Register::AL => 0,
        Register::RCX | Register::ECX | Register::CX | Register::CL => 1,
        Register::RDX | Register::EDX | Register::DX | Register::DL => 2,
        Register::RBX | Register::EBX | Register::BX | Register::BL => 3,
        Register::RSP | Register::ESP | Register::SP | Register::SPL => 4,
        Register::RBP | Register::EBP | Register::BP | Register::BPL => 5,
        Register::RSI | Register::ESI | Register::SI | Register::SIL => 6,
        Register::RDI | Register::EDI | Register::DI | Register::DIL => 7,
        Register::R8 | Register::R8D | Register::R8W | Register::R8L => 8,
        Register::R9 | Register::R9D | Register::R9W | Register::R9L => 9,
        Register::R10 | Register::R10D | Register::R10W | Register::R10L => 10,
        Register::R11 | Register::R11D | Register::R11W | Register::R11L => 11,
        Register::R12 | Register::R12D | Register::R12W | Register::R12L => 12,
        Register::R13 | Register::R13D | Register::R13W | Register::R13L => 13,
        Register::R14 | Register::R14D | Register::R14W | Register::R14L => 14,
        Register::R15 | Register::R15D | Register::R15W | Register::R15L => 15,
        _ => return None,
    })
}

fn x86_any_reg_color(r: Register) -> Option<u32> {
    x86_gpr_color(r).or_else(|| {
        let xmm = match r {
            Register::XMM0 | Register::YMM0 => 0,
            Register::XMM1 | Register::YMM1 => 1,
            Register::XMM2 | Register::YMM2 => 2,
            Register::XMM3 | Register::YMM3 => 3,
            Register::XMM4 | Register::YMM4 => 4,
            Register::XMM5 | Register::YMM5 => 5,
            Register::XMM6 | Register::YMM6 => 6,
            Register::XMM7 | Register::YMM7 => 7,
            Register::XMM8 | Register::YMM8 => 8,
            Register::XMM9 | Register::YMM9 => 9,
            Register::XMM10 | Register::YMM10 => 10,
            Register::XMM11 | Register::YMM11 => 11,
            Register::XMM12 | Register::YMM12 => 12,
            Register::XMM13 | Register::YMM13 => 13,
            Register::XMM14 | Register::YMM14 => 14,
            Register::XMM15 | Register::YMM15 => 15,
            _ => return None,
        };
        Some(16 + xmm)
    })
}

fn iced_imm_val(insn: &iced_x86::Instruction, op: u32) -> Option<u64> {
    Some(match insn.op_kind(op) {
        OpKind::Immediate8 => insn.immediate8() as u64,
        OpKind::Immediate8to32 => insn.immediate8to32() as i64 as u64,
        OpKind::Immediate8to64 => insn.immediate8to64() as u64,
        OpKind::Immediate32 => insn.immediate32() as u64,
        OpKind::Immediate32to64 => insn.immediate32to64() as u64,
        OpKind::Immediate64 => insn.immediate64(),
        _ => return None,
    })
}
