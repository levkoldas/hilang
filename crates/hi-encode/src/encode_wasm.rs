//! State-of-the-art, Rayon-parallelized WebAssembly (`wasm32-wasi`,
//! `wasm32-wasi-threads`, `wasm64-wasi`) binary encoder using `wasm-encoder`.
//!
//! Features:
//! - Ramsey's "Beyond Relooper" (JFP 2022) dominator-tree structured CFG lowering
//! - Proper tail calls (`return_call`, `return_call_indirect`)
//! - Full WASI preview1 syscall marshaling (`fd_write`, `fd_read`, `path_open`,
//!   `fd_close`, `path_filestat_get`, `path_unlink_file`, `path_remove_directory`,
//!   `path_create_directory`, `path_rename`, `fd_readdir`, `clock_time_get`,
//!   `poll_oneoff`, `args_sizes_get`, `args_get`, `environ_sizes_get`, `environ_get`)
//!   with 77-byte WASI→negated Linux errno translation table
//! - Full `wasm64-wasi` 32-bit window (`memory 1`) copying for all WASI calls & `argv`
//! - Full `wasm32-wasi-threads` (`Features::THREADS`): `wasi::thread-spawn`,
//!   exported `wasi_thread_start`, per-thread 4 MiB arena chunks, and
//!   `memory.atomic.wait64` / `memory.atomic.notify`
//! - SIMD128 `v128` vector loops (`fill`, `copy`, `map`, `reduce-*`, `fold-*`)
//! - IEEE-754 binary64 FP via `f64.reinterpret_i64` / `i64.trunc_sat_f64_s`
//! - Rayon-parallel per-function body compilation with deterministic `CodeSection` assembly

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hi_mir::{
    Block, Cond, Features, FuncMap, Function, Inst, Module, Opcode, Term, TermKind, Value,
    for_each_term_use, for_each_use, uses_op, vector_stores,
};
use rayon::prelude::*;
use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, CustomSection, DataCountSection, DataSection,
    ElementSection, Elements, EntityType, ExportKind, ExportSection, Function as WasmFn,
    FunctionSection, GlobalSection, GlobalType, ImportSection, Instruction as WInst, MemArg,
    MemorySection, MemoryType, Module as WasmModule, RefType, TableSection, TableType, TypeSection,
    ValType,
};

use crate::common::{
    ALLOC_TRAP_CODE, ARENA_BYTES, EncodeError, RT_FLUSH, VecStep, function_layout_order,
    is_runtime_function, parse_indirect_sig, parse_vector_program, reduce_identity, tail_call,
    vector_arg_index,
};

/// 77-byte WASI preview1 errno -> Linux errno translation table (index 0..=76).
/// Maps `ENOTCAPABLE` (76) to `EACCES` (13) and out-of-range codes to `EIO` (5).
pub const WASI_ERRNOS: [u8; 77] = [
    0, 7, 13, 98, 99, 97, 11, 114, 9, 74, 16, 125, 10, 103, 111, 104, 35, 89, 33, 122, 17, 14, 27,
    113, 43, 84, 115, 4, 22, 5, 106, 21, 40, 24, 31, 90, 72, 36, 100, 102, 101, 23, 105, 19, 2, 8,
    37, 67, 12, 42, 92, 28, 38, 107, 20, 39, 131, 88, 95, 25, 6, 75, 130, 1, 32, 71, 93, 91, 34,
    30, 29, 3, 116, 110, 26, 18, 13,
];

/// Translates a WASI preview1 errno into a negated Linux errno (0 on success).
#[inline]
pub const fn wasi_to_neg_linux_errno(wasi_errno: u32) -> i64 {
    if wasi_errno == 0 {
        return 0;
    }
    let idx = if (wasi_errno as usize) < WASI_ERRNOS.len() {
        wasi_errno as usize
    } else {
        WASI_EIO as usize
    };
    -(WASI_ERRNOS[idx] as i64)
}

const WASI_EIO: i32 = 29;
const NEG_ENOSYS: i64 = -38;
const WASI_SCRATCH: i64 = 16;
const WASI_PREOPEN: i32 = 3;
const WASI_RIGHTS_READ: i64 = 0x6;
const WASI_RIGHTS_WRITE: i64 = 0x40;
const WASI_RIGHTS_READDIR: i64 = 0x4000;
const WASI_CREATE: i32 = 0x1;
const WASI_DIRECTORY: i32 = 0x2;
const WASI_CREATE_TRUNC: i32 = 0x9;
const WASI_FD_APPEND: i32 = 0x1;
const WASI_FILESTAT_SIZE: u64 = 64;
const WASI_SUBSCRIPTION_SIZE: u64 = 48;
const WASI_EVENT_SIZE: u64 = 32;
const WASI_WINDOW_MAX: u64 = 1 << 30;
const WASI_WINDOW_MEM: u32 = 1;
const WASI_CALL_BUFFERS: u32 = 3;
const WASI_CALL_LOCALS: u32 = 3 + WASI_CALL_BUFFERS; // n, c, cursor, slot[0..3]
const WASM_MAX_PAGES: u64 = 65536;
const THREAD_CHUNK_PAGES: u64 = ARENA_BYTES >> 16;
const WASM_THREAD_START: &str = "wasi_thread_start";
const WASI_THREAD_SPAWN: &str = "thread-spawn";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WasiBufDir {
    Value,
    In,
    Out,
}

#[derive(Debug, Clone, Copy)]
struct WasiParam {
    /// Operand index into `inst.args`, or `-1` for a fixed constant `value`.
    operand: i32,
    value: u64,
    i64_ty: bool,
    buffer: WasiBufDir,
    /// Operand index giving buffer length in bytes, or `-1` for constant `size`.
    length: i32,
    size: u64,
}

impl WasiParam {
    const fn op(operand: i32) -> Self {
        Self {
            operand,
            value: 0,
            i64_ty: false,
            buffer: WasiBufDir::Value,
            length: -1,
            size: 0,
        }
    }

    const fn op_i64(operand: i32) -> Self {
        Self {
            i64_ty: true,
            ..Self::op(operand)
        }
    }

    const fn konst(value: u64) -> Self {
        Self {
            operand: -1,
            value,
            i64_ty: false,
            buffer: WasiBufDir::Value,
            length: -1,
            size: 0,
        }
    }

    const fn konst_i64(value: u64) -> Self {
        Self {
            i64_ty: true,
            ..Self::konst(value)
        }
    }

    const fn in_buf(operand: i32, length: i32) -> Self {
        Self {
            operand,
            value: 0,
            i64_ty: false,
            buffer: WasiBufDir::In,
            length,
            size: 0,
        }
    }

    const fn in_fixed(operand: i32, size: u64) -> Self {
        Self {
            operand,
            value: 0,
            i64_ty: false,
            buffer: WasiBufDir::In,
            length: -1,
            size,
        }
    }

    const fn out_buf(operand: i32, length: i32) -> Self {
        Self {
            operand,
            value: 0,
            i64_ty: false,
            buffer: WasiBufDir::Out,
            length,
            size: 0,
        }
    }

    const fn out_fixed(operand: i32, size: u64) -> Self {
        Self {
            operand,
            value: 0,
            i64_ty: false,
            buffer: WasiBufDir::Out,
            length: -1,
            size,
        }
    }
}

const PREOPEN_PARAM: WasiParam = WasiParam::konst(WASI_PREOPEN as u64);
const FOLLOW_PARAM: WasiParam = WasiParam::konst(1);

fn wasi_call_params(kind: &str) -> Option<&'static [WasiParam]> {
    static FILESTAT: &[WasiParam] = &[
        PREOPEN_PARAM,
        FOLLOW_PARAM,
        WasiParam::in_buf(0, 1),
        WasiParam::op(1),
        WasiParam::out_fixed(2, WASI_FILESTAT_SIZE),
    ];
    static PATH_ONLY: &[WasiParam] = &[PREOPEN_PARAM, WasiParam::in_buf(0, 1), WasiParam::op(1)];
    static RENAME: &[WasiParam] = &[
        PREOPEN_PARAM,
        WasiParam::in_buf(0, 1),
        WasiParam::op(1),
        PREOPEN_PARAM,
        WasiParam::in_buf(2, 3),
        WasiParam::op(3),
    ];
    static READDIR: &[WasiParam] = &[
        WasiParam::op(0),
        WasiParam::out_buf(1, 2),
        WasiParam::op(2),
        WasiParam::op_i64(3),
        WasiParam::out_fixed(4, 4),
    ];
    static CLOCK_TIME_GET: &[WasiParam] = &[
        WasiParam::op(0),
        WasiParam::konst_i64(1),
        WasiParam::out_fixed(1, 8),
    ];
    static POLL_ONEOFF: &[WasiParam] = &[
        WasiParam::in_fixed(0, WASI_SUBSCRIPTION_SIZE),
        WasiParam::out_fixed(1, WASI_EVENT_SIZE),
        WasiParam::konst(1),
        WasiParam::out_fixed(2, 4),
    ];
    static SIZES_GET: &[WasiParam] = &[WasiParam::out_fixed(0, 4), WasiParam::out_fixed(1, 4)];
    static VEC_GET: &[WasiParam] = &[WasiParam::out_buf(0, 2), WasiParam::out_buf(1, 3)];

    Some(match kind {
        "path_filestat_get" | "stat" | "statx" => FILESTAT,
        "unlink" | "rmdir" | "mkdir" => PATH_ONLY,
        "rename" => RENAME,
        "fd_readdir" => READDIR,
        "clock_time_get" | "clock_gettime" => CLOCK_TIME_GET,
        "poll_oneoff" => POLL_ONEOFF,
        "args_sizes_get" | "environ_sizes_get" => SIZES_GET,
        "args_get" | "environ_get" => VEC_GET,
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy)]
struct WasiImportSpec {
    kind: &'static str,
    module: &'static str,
    name: &'static str,
    params: &'static [ValType],
}

const WASI_IMPORTS: &[WasiImportSpec] = &[
    WasiImportSpec {
        kind: "write",
        module: "wasi_snapshot_preview1",
        name: "fd_write",
        params: &[ValType::I32, ValType::I32, ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "read",
        module: "wasi_snapshot_preview1",
        name: "fd_read",
        params: &[ValType::I32, ValType::I32, ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "open",
        module: "wasi_snapshot_preview1",
        name: "path_open",
        params: &[
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I64,
            ValType::I64,
            ValType::I32,
            ValType::I32,
        ],
    },
    WasiImportSpec {
        kind: "close",
        module: "wasi_snapshot_preview1",
        name: "fd_close",
        params: &[ValType::I32],
    },
    WasiImportSpec {
        kind: "args_sizes_get",
        module: "wasi_snapshot_preview1",
        name: "args_sizes_get",
        params: &[ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "args_get",
        module: "wasi_snapshot_preview1",
        name: "args_get",
        params: &[ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "path_filestat_get",
        module: "wasi_snapshot_preview1",
        name: "path_filestat_get",
        params: &[
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
    },
    WasiImportSpec {
        kind: "unlink",
        module: "wasi_snapshot_preview1",
        name: "path_unlink_file",
        params: &[ValType::I32, ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "rmdir",
        module: "wasi_snapshot_preview1",
        name: "path_remove_directory",
        params: &[ValType::I32, ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "mkdir",
        module: "wasi_snapshot_preview1",
        name: "path_create_directory",
        params: &[ValType::I32, ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "rename",
        module: "wasi_snapshot_preview1",
        name: "path_rename",
        params: &[
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
    },
    WasiImportSpec {
        kind: "fd_readdir",
        module: "wasi_snapshot_preview1",
        name: "fd_readdir",
        params: &[
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I64,
            ValType::I32,
        ],
    },
    WasiImportSpec {
        kind: "clock_time_get",
        module: "wasi_snapshot_preview1",
        name: "clock_time_get",
        params: &[ValType::I32, ValType::I64, ValType::I32],
    },
    WasiImportSpec {
        kind: "poll_oneoff",
        module: "wasi_snapshot_preview1",
        name: "poll_oneoff",
        params: &[ValType::I32, ValType::I32, ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "environ_sizes_get",
        module: "wasi_snapshot_preview1",
        name: "environ_sizes_get",
        params: &[ValType::I32, ValType::I32],
    },
    WasiImportSpec {
        kind: "environ_get",
        module: "wasi_snapshot_preview1",
        name: "environ_get",
        params: &[ValType::I32, ValType::I32],
    },
];

const WASI_THREAD_SPAWN_IMPORT: WasiImportSpec = WasiImportSpec {
    kind: WASI_THREAD_SPAWN,
    module: "wasi",
    name: WASI_THREAD_SPAWN,
    params: &[ValType::I32],
};

/// Maps an `Opcode::Sys` target name (including Linux aliases) to its WASI import kind.
fn wasi_import_for(kind: &str, arg_count: usize) -> Option<&'static str> {
    Some(match kind {
        "write" => "write",
        "read" => "read",
        "open" | "create" | "append" | "opendir" => "open",
        "close" => "close",
        "args_sizes_get" => "args_sizes_get",
        "args_get" => "args_get",
        "path_filestat_get" | "stat" | "statx" => "path_filestat_get",
        "unlink" => "unlink",
        "rmdir" => "rmdir",
        "mkdir" => "mkdir",
        "rename" => "rename",
        "fd_readdir" | "getdents" => "fd_readdir",
        "clock_time_get" | "clock_gettime" => "clock_time_get",
        "poll_oneoff" | "nanosleep" => "poll_oneoff",
        "environ_sizes_get" => "environ_sizes_get",
        "environ_get" => "environ_get",
        "environ" => {
            if arg_count <= 2 {
                "environ_sizes_get"
            } else {
                "environ_get"
            }
        }
        _ => return None,
    })
}

pub struct WasmEncoded {
    pub bytes: Vec<u8>,
    pub funcs: Vec<FuncMap>,
}

/// Computes `rodata` + `bss` end offset in linear memory (where the arena starts).
pub fn wasm_rodata_end(m: &Module) -> i64 {
    (m.rodata.bss_base() + m.rodata.bss_size) as i64
}

/// Resolves `Opcode::DataAddr` and `Opcode::FuncAddr` into constant `Opcode::Mov`
/// instructions for Wasm's linear memory & funcref table layout.
pub fn resolve_wasm_data(m: &Module, funcs: &[Function]) -> Result<Vec<Function>, EncodeError> {
    let slots = wasm_table_slots(funcs);
    let mut out = Vec::with_capacity(funcs.len());
    for f in funcs {
        let mut cf = f.clone();
        for b in &mut cf.blocks {
            for inst in &mut b.insts {
                match inst.op {
                    Opcode::DataAddr => {
                        let Some(sym) = m.rodata.symbol(&inst.target) else {
                            return Err(EncodeError::enc(format!(
                                "wasm: {}: unknown constant {:?}",
                                f.name, inst.target
                            )));
                        };
                        *inst = Inst {
                            op: Opcode::Mov,
                            dst: inst.dst,
                            a: Value::Imm(sym.offset as u64),
                            pos: inst.pos,
                            scope: inst.scope,
                            ..Inst::default()
                        };
                    }
                    Opcode::FuncAddr => {
                        let Some(&slot) = slots.get(&inst.target) else {
                            return Err(EncodeError::enc(format!(
                                "wasm: {} takes address of undefined function {:?}",
                                f.name, inst.target
                            )));
                        };
                        *inst = Inst {
                            op: Opcode::Mov,
                            dst: inst.dst,
                            a: Value::Imm(slot as u64),
                            pos: inst.pos,
                            scope: inst.scope,
                            ..Inst::default()
                        };
                    }
                    _ => {}
                }
            }
        }
        out.push(cf);
    }
    Ok(out)
}

fn wasm_table_slots(funcs: &[Function]) -> BTreeMap<String, u32> {
    let mut taken = BTreeSet::new();
    for f in funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::FuncAddr {
                    taken.insert(inst.target.clone());
                }
            }
        }
    }
    let mut slots = BTreeMap::new();
    for f in funcs {
        if taken.contains(&f.name) {
            let idx = slots.len() as u32;
            slots.insert(f.name.clone(), idx);
        }
    }
    slots
}

fn wasm_spawn_targets(funcs: &[Function]) -> Vec<String> {
    let mut targets = BTreeSet::new();
    for f in funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::Spawn {
                    targets.insert(inst.target.clone());
                }
            }
        }
    }
    targets.into_iter().collect()
}

/// Rayon-parallel WebAssembly binary module encoder (`wasm32-wasi`,
/// `wasm32-wasi-threads`, `wasm64-wasi`).
pub fn encode_module(m: &Module, memory64: bool) -> Result<WasmEncoded, EncodeError> {
    if m.functions.is_empty() {
        return Err(EncodeError::enc("wasm: empty module"));
    }
    let order = function_layout_order(m);
    let ordered_orig: Vec<Function> = order.iter().map(|&i| m.functions[i].clone()).collect();
    let funcs = resolve_wasm_data(m, &ordered_orig)?;

    let threads = !memory64 && m.cpu.contains(Features::THREADS);
    let base_global: u32 = if m.profile_bytes > 0 { 3 } else { 2 };

    // Collect required WASI imports in deterministic `WASI_IMPORTS` order.
    let mut used_wasi = BTreeSet::new();
    let mut needs_errno_table = false;
    let mut uses_nanosleep = false;
    for f in &funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                match inst.op {
                    Opcode::Sys => {
                        if let Some(imp) = wasi_import_for(&inst.target, inst.args.len()) {
                            used_wasi.insert(imp);
                            needs_errno_table = true;
                            if inst.target == "nanosleep" {
                                uses_nanosleep = true;
                            }
                        }
                    }
                    Opcode::Argv => {
                        used_wasi.insert("args_sizes_get");
                        used_wasi.insert("args_get");
                    }
                    _ => {}
                }
            }
        }
    }

    let mut import_list = Vec::new();
    let mut sys_imports: HashMap<String, u32> = HashMap::new();
    for spec in WASI_IMPORTS {
        if used_wasi.contains(spec.kind) {
            let idx = 1 + import_list.len() as u32; // 0 is proc_exit
            sys_imports.insert(spec.kind.to_owned(), idx);
            import_list.push(*spec);
        }
    }

    let spawn_targets = if threads {
        wasm_spawn_targets(&funcs)
    } else {
        Vec::new()
    };
    let spawns = !spawn_targets.is_empty();
    if spawns {
        if !m.heap {
            return Err(EncodeError::enc(
                "wasm: a wasi-threads module that spawns requires an arena (heap)",
            ));
        }
        let idx = 1 + import_list.len() as u32;
        sys_imports.insert(WASI_THREAD_SPAWN.to_owned(), idx);
        import_list.push(WASI_THREAD_SPAWN_IMPORT);
    }

    let imported_funcs = 1 + import_list.len() as u32;
    let mut func_indices: HashMap<String, u32> = HashMap::with_capacity(funcs.len() + 1);
    for (i, f) in funcs.iter().enumerate() {
        func_indices.insert(f.name.clone(), imported_funcs + i as u32);
    }
    let thread_start_idx = if spawns {
        let idx = imported_funcs + funcs.len() as u32;
        func_indices.insert(WASM_THREAD_START.to_owned(), idx);
        Some(idx)
    } else {
        None
    };

    // Build TypeSection:
    //   type 0: (i32) -> ()        [proc_exit]
    //   type 1: () -> ()           [_start entry]
    //   type 2..: (n i64) -> i64   [distinct HILANG arities]
    //   then each WASI import's type
    //   then optional wasi_thread_start: (i32, i32) -> ()
    let mut type_of_arity: HashMap<usize, u32> = HashMap::new();
    let mut sig_arities: Vec<usize> = Vec::new();
    let mut type_for = |params: usize| -> u32 {
        if let Some(&idx) = type_of_arity.get(&params) {
            return idx;
        }
        let idx = 2 + sig_arities.len() as u32;
        type_of_arity.insert(params, idx);
        sig_arities.push(params);
        idx
    };

    let entry_is_void = funcs[0].params.is_empty();
    let mut fn_types = Vec::with_capacity(funcs.len() + usize::from(spawns));
    for (i, f) in funcs.iter().enumerate() {
        if i == 0 && entry_is_void {
            fn_types.push(1);
        } else {
            fn_types.push(type_for(f.params.len()));
        }
    }

    // Funcref table for `Opcode::FuncAddr` / `Opcode::CallIndirect`.
    let slots = wasm_table_slots(&ordered_orig);
    let mut table_elems = vec![0u32; slots.len()];
    for (name, slot) in &slots {
        table_elems[*slot as usize] = func_indices[name];
    }
    let mut has_indirect = false;
    for f in &ordered_orig {
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::CallIndirect {
                    has_indirect = true;
                    let sig = parse_indirect_sig(&inst.target)?;
                    type_for(sig.params.len());
                }
            }
        }
    }

    let mut types = TypeSection::new();
    types.ty().function([ValType::I32], []);
    types.ty().function([], []);
    for &arity in &sig_arities {
        let ps = vec![ValType::I64; arity];
        types.ty().function(ps, [ValType::I64]);
    }
    let wasi_type_base = 2 + sig_arities.len() as u32;
    for spec in &import_list {
        types
            .ty()
            .function(spec.params.iter().copied(), [ValType::I32]);
    }
    if spawns {
        let thread_start_ty = wasi_type_base + import_list.len() as u32;
        types.ty().function([ValType::I32, ValType::I32], []);
        fn_types.push(thread_start_ty);
    }

    // Layout linear memory: [rodata][bss][optional 77B WASI_ERRNOS padded to 80B][profile][arena...][scratch]
    let raw_rodata_end = wasm_rodata_end(m);
    let errno_table_offset = (raw_rodata_end + 7) & !7;
    let rodata_end = if needs_errno_table {
        errno_table_offset + 80
    } else {
        raw_rodata_end
    };
    let scratch_reserve = if uses_nanosleep { 128i64 } else { WASI_SCRATCH };
    let mut pages = if m.heap { ARENA_BYTES >> 16 } else { 1 };
    pages = pages.max(((rodata_end + m.profile_bytes as i64 + scratch_reserve + 0xffff) as u64) >> 16);
    let window = memory64 && !import_list.is_empty();

    // ImportSection
    let mut imports = ImportSection::new();
    imports.import("wasi_snapshot_preview1", "proc_exit", EntityType::Function(0));
    for (i, spec) in import_list.iter().enumerate() {
        imports.import(
            spec.module,
            spec.name,
            EntityType::Function(wasi_type_base + i as u32),
        );
    }
    if threads {
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: pages,
                maximum: Some(WASM_MAX_PAGES),
                memory64: false,
                shared: true,
                page_size_log2: None,
            }),
        );
    }

    // FunctionSection
    let mut fn_sec = FunctionSection::new();
    for &ty_idx in &fn_types {
        fn_sec.function(ty_idx);
    }

    // TableSection & ElementSection (only when needed)
    let need_table = !table_elems.is_empty() || has_indirect;
    let mut tables = TableSection::new();
    let mut elems = ElementSection::new();
    if need_table {
        tables.table(TableType {
            element_type: RefType::FUNCREF,
            minimum: table_elems.len() as u64,
            maximum: Some(table_elems.len() as u64),
            table64: false,
            shared: false,
        });
        elems.active(
            Some(0),
            &ConstExpr::i32_const(0),
            Elements::Functions(std::borrow::Cow::Borrowed(&table_elems)),
        );
    }

    // MemorySection (when not importing shared memory)
    let mut memories = MemorySection::new();
    if !threads {
        memories.memory(MemoryType {
            minimum: pages,
            maximum: None,
            memory64,
            shared: false,
            page_size_log2: None,
        });
        if window {
            memories.memory(MemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            });
        }
    }

    // GlobalSection (arena pointer, arena limit, optional profile base, optional thread chunk base)
    let need_globals = m.heap || m.profile_bytes > 0 || threads;
    let mut globals = GlobalSection::new();
    if need_globals {
        globals.global(
            GlobalType {
                val_type: ValType::I64,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i64_const(rodata_end + m.profile_bytes as i64),
        );
        globals.global(
            GlobalType {
                val_type: ValType::I64,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i64_const(((pages << 16) as i64) - scratch_reserve),
        );
        if m.profile_bytes > 0 {
            globals.global(
                GlobalType {
                    val_type: ValType::I64,
                    mutable: false,
                    shared: false,
                },
                &ConstExpr::i64_const(rodata_end),
            );
        }
        if threads {
            globals.global(
                GlobalType {
                    val_type: ValType::I64,
                    mutable: true,
                    shared: false,
                },
                &ConstExpr::i64_const(rodata_end + m.profile_bytes as i64),
            );
        }
    }

    // ExportSection
    let mut exports = ExportSection::new();
    let entry_idx = func_indices
        .get(&m.entry)
        .copied()
        .unwrap_or(imported_funcs);
    exports.export("_start", ExportKind::Func, entry_idx);
    if window {
        exports.export("memory", ExportKind::Memory, WASI_WINDOW_MEM);
        exports.export("heap", ExportKind::Memory, 0);
    } else {
        exports.export("memory", ExportKind::Memory, 0);
    }
    if let Some(ts_idx) = thread_start_idx {
        exports.export(WASM_THREAD_START, ExportKind::Func, ts_idx);
    }

    // Data segments: [0] optional rodata, [next] optional WASI_ERRNOS table
    let has_rodata = !m.rodata.bytes.is_empty();
    let mut passive_inits: Vec<(u32, i32, i32)> = Vec::new(); // (data_index, dst_off, len)
    let mut data_sec = DataSection::new();
    let mut data_count = 0u32;
    if has_rodata {
        if threads {
            data_sec.passive(m.rodata.bytes.iter().copied());
            passive_inits.push((data_count, 0, m.rodata.bytes.len() as i32));
        } else if memory64 {
            data_sec.active(0, &ConstExpr::i64_const(0), m.rodata.bytes.iter().copied());
        } else {
            data_sec.active(0, &ConstExpr::i32_const(0), m.rodata.bytes.iter().copied());
        }
        data_count += 1;
    }
    if needs_errno_table {
        if threads {
            data_sec.passive(WASI_ERRNOS.iter().copied());
            passive_inits.push((
                data_count,
                errno_table_offset as i32,
                WASI_ERRNOS.len() as i32,
            ));
        } else if memory64 {
            data_sec.active(
                0,
                &ConstExpr::i64_const(errno_table_offset),
                WASI_ERRNOS.iter().copied(),
            );
        } else {
            data_sec.active(
                0,
                &ConstExpr::i32_const(errno_table_offset as i32),
                WASI_ERRNOS.iter().copied(),
            );
        }
        data_count += 1;
    }

    // Rayon-parallel per-function body emission!
    let env = WasmSysEnv {
        func_indices: &func_indices,
        sys_imports: &sys_imports,
        type_of_arity: &type_of_arity,
        memory64,
        heap: m.heap,
        scratch_base: rodata_end,
        scratch_reserve,
        errno_table_offset,
        window,
        threads,
        base_global,
        spawn_targets: &spawn_targets,
    };
    let compiled_bodies: Vec<Result<WasmFn, EncodeError>> = funcs
        .par_iter()
        .enumerate()
        .map(|(i, f)| {
            let is_entry = i == 0 && entry_is_void;
            let inits: &[(u32, i32, i32)] = if i == 0 { &passive_inits } else { &[] };
            encode_wasm_function(f, is_entry, inits, &env)
        })
        .collect();

    let mut codes = CodeSection::new();
    let mut func_maps = Vec::with_capacity(funcs.len() + usize::from(spawns));
    for (i, res) in compiled_bodies.into_iter().enumerate() {
        let wfn = res?;
        let sz = wfn.byte_len();
        codes.function(&wfn);
        func_maps.push(FuncMap {
            name: funcs[i].name.clone(),
            offset: i,
            size: sz,
        });
    }
    if spawns {
        let ts_fn = encode_wasi_thread_start(&spawn_targets, &func_indices, base_global, scratch_reserve)?;
        let sz = ts_fn.byte_len();
        codes.function(&ts_fn);
        func_maps.push(FuncMap {
            name: WASM_THREAD_START.to_owned(),
            offset: funcs.len(),
            size: sz,
        });
    }

    // Name CustomSection
    let total_defined = funcs.len() + usize::from(spawns);
    let mut func_names_payload = Vec::new();
    hi_cert::encode_uvarint(&mut func_names_payload, total_defined as u64);
    for f in &funcs {
        let idx = func_indices[&f.name];
        hi_cert::encode_uvarint(&mut func_names_payload, idx as u64);
        hi_cert::encode_uvarint(&mut func_names_payload, f.name.len() as u64);
        func_names_payload.extend_from_slice(f.name.as_bytes());
    }
    if let Some(ts_idx) = thread_start_idx {
        hi_cert::encode_uvarint(&mut func_names_payload, ts_idx as u64);
        hi_cert::encode_uvarint(&mut func_names_payload, WASM_THREAD_START.len() as u64);
        func_names_payload.extend_from_slice(WASM_THREAD_START.as_bytes());
    }
    let mut name_sec_data = Vec::new();
    name_sec_data.push(0x01); // function names subsection
    hi_cert::encode_uvarint(&mut name_sec_data, func_names_payload.len() as u64);
    name_sec_data.extend_from_slice(&func_names_payload);

    // Assemble final module in strict Wasm section order!
    let mut module = WasmModule::new();
    module.section(&types);
    module.section(&imports);
    module.section(&fn_sec);
    if need_table {
        module.section(&tables);
    }
    if !threads {
        module.section(&memories);
    }
    if need_globals {
        module.section(&globals);
    }
    module.section(&exports);
    if need_table {
        module.section(&elems);
    }
    if data_count > 0 && threads {
        module.section(&DataCountSection { count: data_count });
    }
    module.section(&codes);
    if data_count > 0 {
        module.section(&data_sec);
    }
    module.section(&CustomSection {
        name: std::borrow::Cow::Borrowed("name"),
        data: std::borrow::Cow::Borrowed(&name_sec_data),
    });

    Ok(WasmEncoded {
        bytes: module.finish(),
        funcs: func_maps,
    })
}

/// Emits `wasi_thread_start(tid: i32, task: i32) -> ()`:
/// allocates a fresh 4 MiB arena chunk in shared memory, dispatches on `task[0]`
/// (1-based index into `spawn_targets`), writes `f(task[2], task[3])` into
/// `task[1]`, clears `task[0]` atomically to `0`, and wakes the joining thread
/// via `memory.atomic.notify`.
fn encode_wasi_thread_start(
    targets: &[String],
    indices: &HashMap<String, u32>,
    base_global: u32,
    scratch_reserve: i64,
) -> Result<WasmFn, EncodeError> {
    let mut f = WasmFn::new([(1, ValType::I64)]);
    // local 0 = tid (i32), local 1 = task (i32), local 2 = old_pages (i64)
    f.instruction(&WInst::I32Const(THREAD_CHUNK_PAGES as i32));
    f.instruction(&WInst::MemoryGrow(0));
    f.instruction(&WInst::I64ExtendI32S);
    f.instruction(&WInst::LocalTee(2));
    f.instruction(&WInst::I64Const(-1));
    f.instruction(&WInst::I64Eq);
    f.instruction(&WInst::If(BlockType::Empty));
    f.instruction(&WInst::I32Const(ALLOC_TRAP_CODE as i32));
    f.instruction(&WInst::Call(0));
    f.instruction(&WInst::Unreachable);
    f.instruction(&WInst::End);

    for global_idx in [0u32, base_global] {
        f.instruction(&WInst::LocalGet(2));
        f.instruction(&WInst::I64Const(16));
        f.instruction(&WInst::I64Shl);
        f.instruction(&WInst::GlobalSet(global_idx));
    }
    f.instruction(&WInst::LocalGet(2));
    f.instruction(&WInst::I64Const(THREAD_CHUNK_PAGES as i64));
    f.instruction(&WInst::I64Add);
    f.instruction(&WInst::I64Const(16));
    f.instruction(&WInst::I64Shl);
    f.instruction(&WInst::I64Const(scratch_reserve));
    f.instruction(&WInst::I64Sub);
    f.instruction(&WInst::GlobalSet(1));

    let ma_word = MemArg {
        offset: 0,
        align: 3,
        memory_index: 0,
    };
    let ma_notify = MemArg {
        offset: 0,
        align: 2,
        memory_index: 0,
    };
    let push_word_addr = |f: &mut WasmFn, word_idx: i32| {
        f.instruction(&WInst::LocalGet(1));
        f.instruction(&WInst::I32Const(8 * word_idx));
        f.instruction(&WInst::I32Add);
    };
    for (k, target) in targets.iter().enumerate() {
        let &fn_idx = indices.get(target).ok_or_else(|| {
            EncodeError::enc(format!("wasm: unresolved spawn target {target:?}"))
        })?;
        f.instruction(&WInst::LocalGet(1));
        f.instruction(&WInst::I64Load(ma_word));
        f.instruction(&WInst::I64Const((k + 1) as i64));
        f.instruction(&WInst::I64Eq);
        f.instruction(&WInst::If(BlockType::Empty));
        push_word_addr(&mut f, 1);
        for word_idx in [2, 3] {
            push_word_addr(&mut f, word_idx);
            f.instruction(&WInst::I64Load(ma_word));
        }
        f.instruction(&WInst::Call(fn_idx));
        f.instruction(&WInst::I64Store(ma_word));
        f.instruction(&WInst::End);
    }

    f.instruction(&WInst::LocalGet(1));
    f.instruction(&WInst::I64Const(0));
    f.instruction(&WInst::I64AtomicStore(ma_word));
    f.instruction(&WInst::LocalGet(1));
    f.instruction(&WInst::I32Const(1));
    f.instruction(&WInst::MemoryAtomicNotify(ma_notify));
    f.instruction(&WInst::Drop);
    f.instruction(&WInst::End);
    Ok(f)
}

struct WasmSysEnv<'a> {
    func_indices: &'a HashMap<String, u32>,
    sys_imports: &'a HashMap<String, u32>,
    type_of_arity: &'a HashMap<usize, u32>,
    memory64: bool,
    heap: bool,
    scratch_base: i64,
    scratch_reserve: i64,
    errno_table_offset: i64,
    window: bool,
    threads: bool,
    base_global: u32,
    spawn_targets: &'a [String],
}

// ---------------------------------------------------------------------------
// Ramsey "Beyond Relooper" (JFP 2022) Structured CFG Analysis
// ---------------------------------------------------------------------------

struct WasmCfg {
    succ: Vec<Vec<usize>>,
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    merge: Vec<bool>,
    is_loop: Vec<bool>,
}

fn static_if_target(t: &Term) -> Option<&str> {
    let av = t.a.as_imm()?;
    let bv = if t.cmp == Cond::NZ {
        0
    } else {
        t.b.as_imm()?
    };
    if t.cmp.holds(av, bv) {
        Some(&t.then_label)
    } else {
        Some(&t.else_label)
    }
}

fn build_wasm_cfg(blocks: &[Block]) -> Result<WasmCfg, EncodeError> {
    let n = blocks.len();
    let mut index = HashMap::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        index.insert(b.label.as_str(), i);
    }
    let mut succ = vec![Vec::new(); n];
    let mut pred = vec![Vec::new(); n];
    for (i, b) in blocks.iter().enumerate() {
        match b.term.kind {
            TermKind::Branch => {
                let &j = index.get(b.term.then_label.as_str()).ok_or_else(|| {
                    EncodeError::enc(format!("unresolved wasm target {:?}", b.term.then_label))
                })?;
                succ[i].push(j);
                pred[j].push(i);
            }
            TermKind::If => {
                if let Some(taken) = static_if_target(&b.term) {
                    let &j = index.get(taken).ok_or_else(|| {
                        EncodeError::enc(format!("unresolved wasm target {taken:?}"))
                    })?;
                    succ[i].push(j);
                    pred[j].push(i);
                } else {
                    let &jt = index.get(b.term.then_label.as_str()).ok_or_else(|| {
                        EncodeError::enc(format!("unresolved wasm target {:?}", b.term.then_label))
                    })?;
                    let &je = index.get(b.term.else_label.as_str()).ok_or_else(|| {
                        EncodeError::enc(format!("unresolved wasm target {:?}", b.term.else_label))
                    })?;
                    succ[i].push(jt);
                    succ[i].push(je);
                    pred[jt].push(i);
                    pred[je].push(i);
                }
            }
            TermKind::Return | TermKind::Exit => {}
        }
    }

    // Compute RPO from block 0.
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    fn dfs(u: usize, succ: &[Vec<usize>], visited: &mut [bool], post: &mut Vec<usize>) {
        visited[u] = true;
        for &v in &succ[u] {
            if !visited[v] {
                dfs(v, succ, visited, post);
            }
        }
        post.push(u);
    }
    dfs(0, &succ, &mut visited, &mut post);
    post.reverse();
    let rpo = post;
    let mut order = vec![usize::MAX; n];
    for (pos, &b) in rpo.iter().enumerate() {
        order[b] = pos;
    }

    // Cooper-Harvey-Kennedy iterative dominators.
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize], order: &[usize]| -> usize {
        while a != b {
            while order[a] > order[b] {
                a = idom[a];
            }
            while order[b] > order[a] {
                b = idom[b];
            }
        }
        a
    };
    loop {
        let mut changed = false;
        for &b in &rpo[1..] {
            let mut new_idom = usize::MAX;
            for &p in &pred[b] {
                if idom[p] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        p
                    } else {
                        intersect(p, new_idom, &idom, &order)
                    };
                }
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let dominates = |a: usize, mut b: usize| -> bool {
        if order[b] == usize::MAX {
            return false;
        }
        while b != a && b != 0 {
            let next = idom[b];
            if next == b || next == usize::MAX {
                return false;
            }
            b = next;
        }
        b == a
    };

    // Dominator tree children sorted in RPO order!
    let mut children = vec![Vec::new(); n];
    for &b in &rpo[1..] {
        let p = idom[b];
        if p != usize::MAX && p != b {
            children[p].push(b);
        }
    }

    let mut merge = vec![false; n];
    let mut is_loop = vec![false; n];
    let mut forward_in = vec![0usize; n];
    for &u in &rpo {
        for &v in &succ[u] {
            if order[v] > order[u] {
                if forward_in[v] > 0 {
                    merge[v] = true;
                }
                forward_in[v] += 1;
            } else {
                if !dominates(v, u) {
                    return Err(EncodeError::enc(format!(
                        "wasm: irreducible control flow {} -> {}",
                        blocks[u].label, blocks[v].label
                    )));
                }
                is_loop[v] = true;
            }
        }
    }

    Ok(WasmCfg {
        succ,
        order,
        children,
        merge,
        is_loop,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    If,
    Loop,
    Block,
}

#[derive(Debug, Clone, Copy)]
struct Frame {
    kind: FrameKind,
    node: usize,
}

struct WasmFnEncoder<'a> {
    func: &'a Function,
    is_entry: bool,
    env: &'a WasmSysEnv<'a>,
    cfg: Option<WasmCfg>,
    frames: Vec<Frame>,
    param_offset: u32,
    slot_base: u32,
    scratch: u32,
    mul_scratch: u32,
    accumulator: u32,
    i32_locals: u32,
    grow_locals: u32,
    flush: bool,
    out: WasmFn,
}

fn wasm_local_layout(blocks: &[Block]) -> (u32, u32, usize, u32) {
    let mut max_reg: i64 = -1;
    let mut max_slot: i64 = -1;
    let mut vectors = 0usize;
    let mut v128s = 0u32;
    let mut visit = |v: Value| match v {
        Value::VReg(id) => max_reg = max_reg.max(id as i64),
        Value::StackSlot(off) => max_slot = max_slot.max((off / 8) as i64),
        _ => {}
    };
    for b in blocks {
        for_each_term_use(&b.term, &mut visit);
        for inst in &b.insts {
            visit(inst.dst);
            for_each_use(inst, &mut visit);
            if inst.op == Opcode::Vector {
                vectors += 1;
                if inst.target.starts_with("fold-") || inst.target.contains(';') {
                    v128s = 2;
                } else if !vector_stores(inst) {
                    v128s = v128s.max(1);
                }
            }
        }
    }
    ((max_reg + 1) as u32, (max_slot + 1) as u32, vectors, v128s)
}

fn encode_wasm_function(
    func: &Function,
    is_entry: bool,
    passive_inits: &[(u32, i32, i32)],
    env: &WasmSysEnv<'_>,
) -> Result<WasmFn, EncodeError> {
    if func.blocks.is_empty() {
        return Err(EncodeError::enc(format!("wasm: {}: no blocks", func.name)));
    }
    let need_cfg = func.blocks.len() > 1
        || matches!(func.blocks[0].term.kind, TermKind::Branch | TermKind::If);
    let cfg = if need_cfg {
        Some(build_wasm_cfg(&func.blocks)?)
    } else {
        None
    };

    let param_offset = func.params.len() as u32;
    let (regs, slots, vectors, v128s) = wasm_local_layout(&func.blocks);
    let slot_base = param_offset + regs;
    let mut i64_locals = regs + slots;
    let scratch = if vectors > 0 || (env.threads && uses_op(func, Opcode::Join)) {
        let s = param_offset + i64_locals;
        i64_locals += 1;
        s
    } else {
        0
    };
    let need_mulhi = uses_op(func, Opcode::MulHi) || uses_op(func, Opcode::UMulHi);
    let mul_scratch = if need_mulhi {
        let s = param_offset + i64_locals;
        i64_locals += 4;
        s
    } else {
        0
    };
    let mut next = param_offset + i64_locals;
    let accumulator = if v128s > 0 {
        let a = next;
        next += v128s;
        a
    } else {
        0
    };
    let mut locals32 = 0u32;
    if uses_op(func, Opcode::Argv) {
        locals32 = 3;
    }
    if uses_op(func, Opcode::Sys) {
        locals32 = locals32.max(if env.memory64 { WASI_CALL_LOCALS.max(5) } else { 5 });
    }
    let i32_locals = next;
    next += locals32;

    let grow_count = if env.threads && (uses_op(func, Opcode::Alloc) || uses_op(func, Opcode::Argv))
    {
        2u32
    } else {
        0
    };
    let grow_locals = next;

    let mut decls: Vec<(u32, ValType)> = Vec::new();
    if i64_locals > 0 {
        decls.push((i64_locals, ValType::I64));
    }
    if v128s > 0 {
        decls.push((v128s, ValType::V128));
    }
    if locals32 > 0 {
        decls.push((locals32, ValType::I32));
    }
    if grow_count > 0 {
        decls.push((grow_count, ValType::I64));
    }

    let mut enc = WasmFnEncoder {
        func,
        is_entry,
        env,
        cfg,
        frames: Vec::new(),
        param_offset,
        slot_base,
        scratch,
        mul_scratch,
        accumulator,
        i32_locals,
        grow_locals,
        flush: !is_runtime_function(&func.name),
        out: WasmFn::new(decls),
    };

    for &(data_index, dst_off, len) in passive_inits {
        enc.out.instruction(&WInst::I32Const(dst_off));
        enc.out.instruction(&WInst::I32Const(0));
        enc.out.instruction(&WInst::I32Const(len));
        enc.out.instruction(&WInst::MemoryInit { mem: 0, data_index });
        enc.out.instruction(&WInst::DataDrop(data_index));
    }

    if enc.cfg.is_some() {
        enc.do_tree(0)?;
    } else {
        enc.emit_block(0)?;
    }
    enc.out.instruction(&WInst::Unreachable);
    enc.out.instruction(&WInst::End);
    Ok(enc.out)
}

impl WasmFnEncoder<'_> {
    fn local(&self, v: Value) -> Result<u32, EncodeError> {
        match v {
            Value::VReg(id) => Ok(id + self.param_offset),
            Value::StackSlot(off) => {
                if !off.is_multiple_of(8) {
                    return Err(EncodeError::enc(format!("invalid wasm stack slot {off}")));
                }
                Ok(self.slot_base + off / 8)
            }
            other => Err(EncodeError::enc(format!("unsupported wasm local {other}"))),
        }
    }

    fn push(&mut self, v: Value) -> Result<(), EncodeError> {
        match v {
            Value::Imm(imm) => {
                self.out.instruction(&WInst::I64Const(imm as i64));
                Ok(())
            }
            Value::None => {
                self.out.instruction(&WInst::I64Const(0));
                Ok(())
            }
            _ => {
                let idx = self.local(v)?;
                self.out.instruction(&WInst::LocalGet(idx));
                Ok(())
            }
        }
    }

    fn push_i32(&mut self, v: Value) -> Result<(), EncodeError> {
        self.push(v)?;
        self.out.instruction(&WInst::I32WrapI64);
        Ok(())
    }

    fn local_set(&mut self, v: Value) -> Result<(), EncodeError> {
        if v.is_none() {
            self.out.instruction(&WInst::Drop);
            return Ok(());
        }
        let idx = self.local(v)?;
        self.out.instruction(&WInst::LocalSet(idx));
        Ok(())
    }

    fn push_f64(&mut self, v: Value) -> Result<(), EncodeError> {
        self.push(v)?;
        self.out.instruction(&WInst::F64ReinterpretI64);
        Ok(())
    }

    fn mem_arg(align: u32, offset: u64, memory_index: u32) -> MemArg {
        MemArg {
            offset,
            align,
            memory_index,
        }
    }

    fn wasi_mem_idx(&self) -> u32 {
        if self.env.window { WASI_WINDOW_MEM } else { 0 }
    }

    fn push_scratch(&mut self) {
        if self.env.memory64 {
            self.out.instruction(&WInst::I32Const(0));
        } else if self.env.heap {
            self.out.instruction(&WInst::GlobalGet(0));
            self.out.instruction(&WInst::I32WrapI64);
        } else {
            self.out
                .instruction(&WInst::I32Const(self.env.scratch_base as i32));
        }
    }

    /// Emits a branchless 77-byte table lookup translating the `i32` WASI errno
    /// stored in `errno_local` to a negated Linux errno (`i64`), or `0` on success.
    fn emit_translate_wasi_errno(&mut self, errno_local: u32) {
        self.out.instruction(&WInst::I64Const(0));
        self.out.instruction(&WInst::LocalGet(errno_local));
        self.out.instruction(&WInst::I32Const(WASI_EIO));
        self.out.instruction(&WInst::LocalGet(errno_local));
        self.out
            .instruction(&WInst::I32Const((WASI_ERRNOS.len() - 1) as i32));
        self.out.instruction(&WInst::I32LeU);
        self.out.instruction(&WInst::Select);
        if self.env.memory64 {
            self.out.instruction(&WInst::I64ExtendI32U);
            self.out
                .instruction(&WInst::I64Const(self.env.errno_table_offset));
            self.out.instruction(&WInst::I64Add);
        } else {
            self.out
                .instruction(&WInst::I32Const(self.env.errno_table_offset as i32));
            self.out.instruction(&WInst::I32Add);
        }
        self.out
            .instruction(&WInst::I64Load8U(Self::mem_arg(0, 0, 0)));
        self.out.instruction(&WInst::I64Sub);
    }

    /// Grows `memory 1` (the wasm64 WASI window) until `WASI_SCRATCH + local[n]`
    /// bytes fit. Uses `i32_locals` (`n`) and `i32_locals + 1` (`c`).
    fn emit_grow_window(&mut self) {
        let n = self.i32_locals;
        let c = self.i32_locals + 1;
        self.out.instruction(&WInst::LocalGet(n));
        self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::MemorySize(WASI_WINDOW_MEM));
        self.out.instruction(&WInst::I32Const(16));
        self.out.instruction(&WInst::I32Shl);
        self.out.instruction(&WInst::I32Sub);
        self.out.instruction(&WInst::LocalTee(c));
        self.out.instruction(&WInst::I32Const(0));
        self.out.instruction(&WInst::I32GtS);
        self.out.instruction(&WInst::If(BlockType::Empty));
        self.out.instruction(&WInst::LocalGet(c));
        self.out.instruction(&WInst::I32Const(0xffff));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::I32Const(16));
        self.out.instruction(&WInst::I32ShrU);
        self.out.instruction(&WInst::MemoryGrow(WASI_WINDOW_MEM));
        self.out.instruction(&WInst::I32Const(-1));
        self.out.instruction(&WInst::I32Eq);
        self.out.instruction(&WInst::If(BlockType::Empty));
        self.out.instruction(&WInst::I32Const(ALLOC_TRAP_CODE as i32));
        self.out.instruction(&WInst::Call(0));
        self.out.instruction(&WInst::Unreachable);
        self.out.instruction(&WInst::End);
        self.out.instruction(&WInst::End);
    }

    /// Grows the shared arena in `wasi-threads` mode by `max(need_pages, THREAD_CHUNK_PAGES)`
    /// (with `need_pages: i64` on top of stack). Moves arena pointer and base to the
    /// newly allocated chunk if another thread grew shared memory concurrently.
    fn emit_grow_shared(&mut self) {
        let pages = self.grow_locals;
        let old = self.grow_locals + 1;
        self.out.instruction(&WInst::LocalTee(pages));
        self.out
            .instruction(&WInst::I64Const(THREAD_CHUNK_PAGES as i64));
        self.out.instruction(&WInst::LocalGet(pages));
        self.out
            .instruction(&WInst::I64Const(THREAD_CHUNK_PAGES as i64));
        self.out.instruction(&WInst::I64GtU);
        self.out.instruction(&WInst::Select);
        self.out.instruction(&WInst::LocalTee(pages));
        self.out.instruction(&WInst::I32WrapI64);
        self.out.instruction(&WInst::MemoryGrow(0));
        self.out.instruction(&WInst::I64ExtendI32S);
        self.out.instruction(&WInst::LocalTee(old));
        self.out.instruction(&WInst::I64Const(-1));
        self.out.instruction(&WInst::I64Eq);
        self.out.instruction(&WInst::If(BlockType::Empty));
        if self.flush
            && let Some(&flush_idx) = self.env.func_indices.get(RT_FLUSH)
        {
            self.out.instruction(&WInst::Call(flush_idx));
            self.out.instruction(&WInst::Drop);
        }
        self.out.instruction(&WInst::I32Const(ALLOC_TRAP_CODE as i32));
        self.out.instruction(&WInst::Call(0));
        self.out.instruction(&WInst::Unreachable);
        self.out.instruction(&WInst::End);

        // If old << 16 != limit + scratch_reserve, another thread grew in between:
        // move pointer and base_global to the new chunk start.
        self.out.instruction(&WInst::LocalGet(old));
        self.out.instruction(&WInst::I64Const(16));
        self.out.instruction(&WInst::I64Shl);
        self.out.instruction(&WInst::GlobalGet(1));
        self.out
            .instruction(&WInst::I64Const(self.env.scratch_reserve));
        self.out.instruction(&WInst::I64Add);
        self.out.instruction(&WInst::I64Ne);
        self.out.instruction(&WInst::If(BlockType::Empty));
        for g in [0u32, self.env.base_global] {
            self.out.instruction(&WInst::LocalGet(old));
            self.out.instruction(&WInst::I64Const(16));
            self.out.instruction(&WInst::I64Shl);
            self.out.instruction(&WInst::GlobalSet(g));
        }
        self.out.instruction(&WInst::End);

        // limit = ((old + pages) << 16) - scratch_reserve
        self.out.instruction(&WInst::LocalGet(old));
        self.out.instruction(&WInst::LocalGet(pages));
        self.out.instruction(&WInst::I64Add);
        self.out.instruction(&WInst::I64Const(16));
        self.out.instruction(&WInst::I64Shl);
        self.out
            .instruction(&WInst::I64Const(self.env.scratch_reserve));
        self.out.instruction(&WInst::I64Sub);
        self.out.instruction(&WInst::GlobalSet(1));
    }

    // --- Beyond Relooper Structured Control ---

    fn do_tree(&mut self, x: usize) -> Result<(), EncodeError> {
        let (is_loop, children) = {
            let cfg = self.cfg.as_ref().unwrap();
            (cfg.is_loop[x], cfg.children[x].clone())
        };
        if !is_loop {
            return self.node_within(x, &children);
        }
        self.out.instruction(&WInst::Loop(BlockType::Empty));
        self.frames.push(Frame {
            kind: FrameKind::Loop,
            node: x,
        });
        self.node_within(x, &children)?;
        self.frames.pop();
        self.out.instruction(&WInst::End);
        Ok(())
    }

    fn node_within(&mut self, x: usize, mut children: &[usize]) -> Result<(), EncodeError> {
        {
            let cfg = self.cfg.as_ref().unwrap();
            while let Some(&last) = children.last() {
                if cfg.merge[last] {
                    break;
                }
                children = &children[..children.len() - 1];
            }
        }
        if children.is_empty() {
            return self.emit_block(x);
        }
        let merge = *children.last().unwrap();
        let rest = &children[..children.len() - 1];
        self.out.instruction(&WInst::Block(BlockType::Empty));
        self.frames.push(Frame {
            kind: FrameKind::Block,
            node: merge,
        });
        self.node_within(x, rest)?;
        self.frames.pop();
        self.out.instruction(&WInst::End);
        self.do_tree(merge)
    }

    fn needs_br(&self, src: usize, dst: usize) -> bool {
        let cfg = self.cfg.as_ref().unwrap();
        cfg.order[dst] <= cfg.order[src] || cfg.merge[dst]
    }

    fn depth(&self, src: usize, dst: usize) -> Result<(u32, bool), EncodeError> {
        let cfg = self.cfg.as_ref().unwrap();
        let kind = if cfg.order[dst] <= cfg.order[src] {
            FrameKind::Loop
        } else {
            FrameKind::Block
        };
        let mut falls = kind == FrameKind::Block;
        for (rev_i, f) in self.frames.iter().rev().enumerate() {
            if f.kind == kind && f.node == dst {
                return Ok((rev_i as u32, falls));
            }
            if f.kind != FrameKind::If {
                falls = false;
            }
        }
        Err(EncodeError::enc(format!(
            "no enclosing wasm label for {:?}",
            self.func.blocks[dst].label
        )))
    }

    fn branch(&mut self, src: usize, dst: usize) -> Result<(), EncodeError> {
        if !self.needs_br(src, dst) {
            return self.do_tree(dst);
        }
        let (d, falls) = self.depth(src, dst)?;
        if !falls {
            self.out.instruction(&WInst::Br(d));
        }
        Ok(())
    }

    fn emit_block(&mut self, x: usize) -> Result<(), EncodeError> {
        let blk = &self.func.blocks[x];
        let tc = if self.is_entry { None } else { tail_call(blk) };
        let end = if tc.is_some() {
            blk.insts.len() - 1
        } else {
            blk.insts.len()
        };
        for inst in &blk.insts[..end] {
            self.instr(inst)?;
        }
        if let Some(tail) = tc {
            return self.emit_tail_call(tail);
        }
        self.emit_term(x, &blk.term)
    }

    fn emit_tail_call(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        for &arg in &inst.args {
            self.push(arg)?;
        }
        if inst.op == Opcode::CallIndirect {
            let sig = parse_indirect_sig(&inst.target)?;
            let &ty = self
                .env
                .type_of_arity
                .get(&sig.params.len())
                .ok_or_else(|| EncodeError::enc("missing indirect call wasm type"))?;
            self.push_i32(inst.a)?;
            self.out.instruction(&WInst::ReturnCallIndirect {
                type_index: ty,
                table_index: 0,
            });
            return Ok(());
        }
        let &idx = self
            .env
            .func_indices
            .get(&inst.target)
            .ok_or_else(|| EncodeError::enc(format!("unresolved wasm call {:?}", inst.target)))?;
        self.out.instruction(&WInst::ReturnCall(idx));
        Ok(())
    }

    fn push_cond(&mut self, c: Cond, a: Value, b: Value) -> Result<(), EncodeError> {
        match c {
            Cond::NZ => {
                self.push(a)?;
                self.out.instruction(&WInst::I64Eqz);
                self.out.instruction(&WInst::I32Eqz);
                Ok(())
            }
            Cond::TestZ => {
                self.push(a)?;
                self.push(b)?;
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::I64Eqz);
                Ok(())
            }
            Cond::TestNZ => {
                self.push(a)?;
                self.push(b)?;
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::I64Eqz);
                self.out.instruction(&WInst::I32Eqz);
                Ok(())
            }
            _ => {
                self.push(a)?;
                self.push(b)?;
                let op = match c {
                    Cond::Eq => WInst::I64Eq,
                    Cond::Ne => WInst::I64Ne,
                    Cond::Lt => WInst::I64LtS,
                    Cond::Gt => WInst::I64GtS,
                    Cond::Le => WInst::I64LeS,
                    Cond::Ge => WInst::I64GeS,
                    _ => unreachable!(),
                };
                self.out.instruction(&op);
                Ok(())
            }
        }
    }

    fn push_not_cond(&mut self, c: Cond, a: Value, b: Value) -> Result<(), EncodeError> {
        if c == Cond::NZ {
            self.push(a)?;
            self.out.instruction(&WInst::I64Eqz);
            return Ok(());
        }
        let inv = c
            .inverse()
            .ok_or_else(|| EncodeError::enc("condition has no inverse"))?;
        self.push_cond(inv, a, b)
    }

    fn address(&mut self, base: Value, index: Value) -> Result<(), EncodeError> {
        self.push(base)?;
        self.push(index)?;
        self.out.instruction(&WInst::I64Const(3));
        self.out.instruction(&WInst::I64Shl);
        self.out.instruction(&WInst::I64Add);
        if !self.env.memory64 {
            self.out.instruction(&WInst::I32WrapI64);
        }
        Ok(())
    }

    fn instr(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        match inst.op {
            Opcode::Mov => {
                self.push(inst.a)?;
                self.local_set(inst.dst)
            }
            Opcode::Popcnt | Opcode::Clz | Opcode::Ctz => {
                self.push(inst.a)?;
                let op = match inst.op {
                    Opcode::Clz => WInst::I64Clz,
                    Opcode::Ctz => WInst::I64Ctz,
                    _ => WInst::I64Popcnt,
                };
                self.out.instruction(&op);
                self.local_set(inst.dst)
            }
            Opcode::AndNot => {
                self.push(inst.a)?;
                self.push(inst.b)?;
                self.out.instruction(&WInst::I64Const(-1));
                self.out.instruction(&WInst::I64Xor);
                self.out.instruction(&WInst::I64And);
                self.local_set(inst.dst)
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Mod
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::Sar => {
                self.push(inst.a)?;
                self.push(inst.b)?;
                let op = match inst.op {
                    Opcode::Add => WInst::I64Add,
                    Opcode::Sub => WInst::I64Sub,
                    Opcode::Mul => WInst::I64Mul,
                    Opcode::Div => WInst::I64DivS,
                    Opcode::Mod => WInst::I64RemS,
                    Opcode::And => WInst::I64And,
                    Opcode::Or => WInst::I64Or,
                    Opcode::Xor => WInst::I64Xor,
                    Opcode::Shl => WInst::I64Shl,
                    _ => WInst::I64ShrS,
                };
                self.out.instruction(&op);
                self.local_set(inst.dst)
            }
            Opcode::MulHi | Opcode::UMulHi => {
                let a_loc = self.mul_scratch;
                let b_loc = self.mul_scratch + 1;
                let p1_loc = self.mul_scratch + 2;
                let p2_loc = self.mul_scratch + 3;
                self.push(inst.a)?;
                self.out.instruction(&WInst::LocalSet(a_loc));
                self.push(inst.b)?;
                self.out.instruction(&WInst::LocalSet(b_loc));

                self.out.instruction(&WInst::LocalGet(a_loc));
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::LocalGet(b_loc));
                self.out.instruction(&WInst::I64Const(0xffff_ffff));
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::I64Mul);
                self.out.instruction(&WInst::LocalSet(p1_loc));

                self.out.instruction(&WInst::LocalGet(a_loc));
                self.out.instruction(&WInst::I64Const(0xffff_ffff));
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::LocalGet(b_loc));
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::I64Mul);
                self.out.instruction(&WInst::LocalSet(p2_loc));

                self.out.instruction(&WInst::LocalGet(a_loc));
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::LocalGet(b_loc));
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::I64Mul);

                self.out.instruction(&WInst::LocalGet(p1_loc));
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::I64Add);
                self.out.instruction(&WInst::LocalGet(p2_loc));
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::I64Add);

                self.out.instruction(&WInst::LocalGet(a_loc));
                self.out.instruction(&WInst::I64Const(0xffff_ffff));
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::LocalGet(b_loc));
                self.out.instruction(&WInst::I64Const(0xffff_ffff));
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::I64Mul);
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::LocalGet(p1_loc));
                self.out.instruction(&WInst::I64Const(0xffff_ffff));
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::I64Add);
                self.out.instruction(&WInst::LocalGet(p2_loc));
                self.out.instruction(&WInst::I64Const(0xffff_ffff));
                self.out.instruction(&WInst::I64And);
                self.out.instruction(&WInst::I64Add);
                self.out.instruction(&WInst::I64Const(32));
                self.out.instruction(&WInst::I64ShrU);
                self.out.instruction(&WInst::I64Add);

                if inst.op == Opcode::MulHi {
                    self.out.instruction(&WInst::LocalGet(a_loc));
                    self.out.instruction(&WInst::I64Const(63));
                    self.out.instruction(&WInst::I64ShrS);
                    self.out.instruction(&WInst::LocalGet(b_loc));
                    self.out.instruction(&WInst::I64And);
                    self.out.instruction(&WInst::I64Sub);
                    self.out.instruction(&WInst::LocalGet(b_loc));
                    self.out.instruction(&WInst::I64Const(63));
                    self.out.instruction(&WInst::I64ShrS);
                    self.out.instruction(&WInst::LocalGet(a_loc));
                    self.out.instruction(&WInst::I64And);
                    self.out.instruction(&WInst::I64Sub);
                }
                self.local_set(inst.dst)
            }
            Opcode::SetEq
            | Opcode::SetNe
            | Opcode::SetLt
            | Opcode::SetLe
            | Opcode::SetGt
            | Opcode::SetGe => {
                let c = Cond::of_set_op(inst.op).unwrap();
                self.push_cond(c, inst.a, inst.b)?;
                self.out.instruction(&WInst::I64ExtendI32U);
                self.local_set(inst.dst)
            }
            Opcode::Select => {
                self.push(inst.c)?;
                self.push(inst.d)?;
                self.push_cond(inst.cmp, inst.a, inst.b)?;
                self.out.instruction(&WInst::Select);
                self.local_set(inst.dst)
            }
            Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FEq
            | Opcode::FNe
            | Opcode::FLt
            | Opcode::FLe => {
                self.push_f64(inst.a)?;
                self.push_f64(inst.b)?;
                let (op, cmp) = match inst.op {
                    Opcode::FAdd => (WInst::F64Add, false),
                    Opcode::FSub => (WInst::F64Sub, false),
                    Opcode::FMul => (WInst::F64Mul, false),
                    Opcode::FDiv => (WInst::F64Div, false),
                    Opcode::FEq => (WInst::F64Eq, true),
                    Opcode::FNe => (WInst::F64Ne, true),
                    Opcode::FLt => (WInst::F64Lt, true),
                    _ => (WInst::F64Le, true),
                };
                self.out.instruction(&op);
                if cmp {
                    self.out.instruction(&WInst::I64ExtendI32U);
                } else {
                    self.out.instruction(&WInst::I64ReinterpretF64);
                }
                self.local_set(inst.dst)
            }
            Opcode::FSqrt => {
                self.push_f64(inst.a)?;
                self.out.instruction(&WInst::F64Sqrt);
                self.out.instruction(&WInst::I64ReinterpretF64);
                self.local_set(inst.dst)
            }
            Opcode::IntToFloat => {
                self.push(inst.a)?;
                self.out.instruction(&WInst::F64ConvertI64S);
                self.out.instruction(&WInst::I64ReinterpretF64);
                self.local_set(inst.dst)
            }
            Opcode::FloatToInt => {
                self.push_f64(inst.a)?;
                self.out.instruction(&WInst::I64TruncSatF64S);
                self.local_set(inst.dst)
            }
            Opcode::Call => {
                let &idx = self.env.func_indices.get(&inst.target).ok_or_else(|| {
                    EncodeError::enc(format!("unresolved wasm call {:?}", inst.target))
                })?;
                for &arg in &inst.args {
                    self.push(arg)?;
                }
                self.out.instruction(&WInst::Call(idx));
                self.local_set(inst.dst)
            }
            Opcode::CallIndirect => {
                let sig = parse_indirect_sig(&inst.target)?;
                let &ty = self
                    .env
                    .type_of_arity
                    .get(&sig.params.len())
                    .ok_or_else(|| EncodeError::enc("missing indirect call wasm type"))?;
                for &arg in &inst.args {
                    self.push(arg)?;
                }
                self.push_i32(inst.a)?;
                self.out.instruction(&WInst::CallIndirect {
                    type_index: ty,
                    table_index: 0,
                });
                self.local_set(inst.dst)
            }
            Opcode::LoadParam => {
                let idx = inst.b.as_imm().unwrap_or(0) as u32;
                self.out.instruction(&WInst::LocalGet(idx));
                self.local_set(inst.dst)
            }
            Opcode::Alloc => {
                if self.env.threads {
                    self.emit_alloc_shared(inst)
                } else {
                    self.emit_alloc(inst)
                }
            }
            Opcode::Load => {
                self.address(inst.a, inst.b)?;
                self.out
                    .instruction(&WInst::I64Load(Self::mem_arg(3, 0, 0)));
                self.local_set(inst.dst)
            }
            Opcode::Store => {
                self.address(inst.a, inst.b)?;
                self.push(inst.c)?;
                self.out
                    .instruction(&WInst::I64Store(Self::mem_arg(3, 0, 0)));
                Ok(())
            }
            Opcode::LoadByte => {
                self.push(inst.a)?;
                self.push(inst.b)?;
                self.out.instruction(&WInst::I64Add);
                if !self.env.memory64 {
                    self.out.instruction(&WInst::I32WrapI64);
                }
                self.out
                    .instruction(&WInst::I64Load8U(Self::mem_arg(0, 0, 0)));
                self.local_set(inst.dst)
            }
            Opcode::StoreByte => {
                self.push(inst.a)?;
                self.push(inst.b)?;
                self.out.instruction(&WInst::I64Add);
                if !self.env.memory64 {
                    self.out.instruction(&WInst::I32WrapI64);
                }
                self.push(inst.c)?;
                self.out
                    .instruction(&WInst::I64Store8(Self::mem_arg(0, 0, 0)));
                Ok(())
            }
            Opcode::HeapMark => {
                self.out.instruction(&WInst::GlobalGet(0));
                self.local_set(inst.dst)
            }
            Opcode::HeapReset => {
                if self.env.threads {
                    self.push(inst.a)?;
                    self.out
                        .instruction(&WInst::GlobalGet(self.env.base_global));
                    self.out.instruction(&WInst::I64GeU);
                    self.out.instruction(&WInst::If(BlockType::Empty));
                    self.push(inst.a)?;
                    self.out.instruction(&WInst::GlobalSet(0));
                    self.out.instruction(&WInst::End);
                    return Ok(());
                }
                self.push(inst.a)?;
                self.out.instruction(&WInst::GlobalSet(0));
                Ok(())
            }
            Opcode::ProfileBase => {
                self.out.instruction(&WInst::GlobalGet(2));
                self.local_set(inst.dst)
            }
            Opcode::Fence => {
                self.out.instruction(&WInst::AtomicFence);
                Ok(())
            }
            Opcode::Prefetch => Ok(()),
            Opcode::Atomic => self.emit_atomic(inst),
            Opcode::Vector => self.emit_vector(inst),
            Opcode::Argv => self.emit_argv(inst),
            Opcode::Sys => self.emit_sys(inst),
            Opcode::Spawn => self.emit_spawn(inst),
            Opcode::Join => self.emit_join(inst),
            other => Err(EncodeError::enc(format!("unsupported wasm opcode {other}"))),
        }
    }

    fn emit_alloc(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        self.out.instruction(&WInst::GlobalGet(1));
        self.out.instruction(&WInst::GlobalGet(0));
        self.out.instruction(&WInst::I64Sub);
        self.out.instruction(&WInst::I64Const(3));
        self.out.instruction(&WInst::I64ShrU);
        self.push(inst.a)?;
        self.out.instruction(&WInst::I64LtU);
        self.out.instruction(&WInst::If(BlockType::Empty));

        let push_missing = |e: &mut Self| -> Result<(), EncodeError> {
            e.push(inst.a)?;
            e.out.instruction(&WInst::I64Const(3));
            e.out.instruction(&WInst::I64Shl);
            e.out.instruction(&WInst::GlobalGet(1));
            e.out.instruction(&WInst::GlobalGet(0));
            e.out.instruction(&WInst::I64Sub);
            e.out.instruction(&WInst::I64Sub);
            e.out.instruction(&WInst::I64Const(65535));
            e.out.instruction(&WInst::I64Add);
            e.out.instruction(&WInst::I64Const(16));
            e.out.instruction(&WInst::I64ShrU);
            Ok(())
        };
        let push_size = |e: &mut Self| {
            e.out.instruction(&WInst::MemorySize(0));
            if !e.env.memory64 {
                e.out.instruction(&WInst::I64ExtendI32U);
            }
        };
        push_missing(self)?;
        push_size(self);
        push_missing(self)?;
        push_size(self);
        self.out.instruction(&WInst::I64GtU);
        self.out.instruction(&WInst::Select);
        if !self.env.memory64 {
            self.out.instruction(&WInst::I32WrapI64);
        }
        self.out.instruction(&WInst::MemoryGrow(0));
        if self.env.memory64 {
            self.out.instruction(&WInst::I64Const(-1));
            self.out.instruction(&WInst::I64Eq);
        } else {
            self.out.instruction(&WInst::I32Const(-1));
            self.out.instruction(&WInst::I32Eq);
        }
        self.out.instruction(&WInst::If(BlockType::Empty));
        if self.flush
            && let Some(&flush_idx) = self.env.func_indices.get(RT_FLUSH)
        {
            self.out.instruction(&WInst::Call(flush_idx));
            self.out.instruction(&WInst::Drop);
        }
        self.out.instruction(&WInst::I32Const(ALLOC_TRAP_CODE as i32));
        self.out.instruction(&WInst::Call(0));
        self.out.instruction(&WInst::Unreachable);
        self.out.instruction(&WInst::End);

        push_size(self);
        self.out.instruction(&WInst::I64Const(16));
        self.out.instruction(&WInst::I64Shl);
        self.out
            .instruction(&WInst::I64Const(self.env.scratch_reserve));
        self.out.instruction(&WInst::I64Sub);
        self.out.instruction(&WInst::GlobalSet(1));
        self.out.instruction(&WInst::End);

        self.out.instruction(&WInst::GlobalGet(0));
        self.out.instruction(&WInst::GlobalGet(0));
        self.push(inst.a)?;
        self.out.instruction(&WInst::I64Const(3));
        self.out.instruction(&WInst::I64Shl);
        self.out.instruction(&WInst::I64Add);
        self.out.instruction(&WInst::GlobalSet(0));
        self.local_set(inst.dst)
    }

    fn emit_alloc_shared(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        self.out.instruction(&WInst::GlobalGet(1));
        self.out.instruction(&WInst::GlobalGet(0));
        self.out.instruction(&WInst::I64Sub);
        self.out.instruction(&WInst::I64Const(3));
        self.out.instruction(&WInst::I64ShrU);
        self.push(inst.a)?;
        self.out.instruction(&WInst::I64LtU);
        self.out.instruction(&WInst::If(BlockType::Empty));
        for _ in 0..2 {
            self.push(inst.a)?;
            self.out.instruction(&WInst::I64Const(1 << 30));
        }
        self.out.instruction(&WInst::I64LtU);
        self.out.instruction(&WInst::Select);
        self.out
            .instruction(&WInst::I64Const((8192 + (self.env.scratch_reserve + 7) / 8) - 1));
        self.out.instruction(&WInst::I64Add);
        self.out.instruction(&WInst::I64Const(13));
        self.out.instruction(&WInst::I64ShrU);
        self.emit_grow_shared();
        self.out.instruction(&WInst::End);

        self.out.instruction(&WInst::GlobalGet(0));
        self.out.instruction(&WInst::GlobalGet(0));
        self.push(inst.a)?;
        self.out.instruction(&WInst::I64Const(3));
        self.out.instruction(&WInst::I64Shl);
        self.out.instruction(&WInst::I64Add);
        self.out.instruction(&WInst::GlobalSet(0));
        self.local_set(inst.dst)
    }

    fn emit_spawn(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let task = inst.args[0];
        if !self.env.threads {
            return Err(EncodeError::enc(
                "wasm: spawn requires wasi-threads (Features::THREADS)",
            ));
        }
        let mark = self
            .env
            .spawn_targets
            .iter()
            .position(|t| t == &inst.target)
            .map(|p| p + 1)
            .ok_or_else(|| {
                EncodeError::enc(format!(
                    "wasm: spawn of {:?} missing from wasi_thread_start",
                    inst.target
                ))
            })?;
        let &spawn_fn = self.env.sys_imports.get(WASI_THREAD_SPAWN).ok_or_else(|| {
            EncodeError::enc("wasm: spawn without wasi::thread-spawn import")
        })?;
        self.address(task, Value::Imm(0))?;
        self.out.instruction(&WInst::I64Const(mark as i64));
        self.out
            .instruction(&WInst::I64Store(Self::mem_arg(3, 0, 0)));
        self.address(task, Value::Imm(0))?;
        self.out.instruction(&WInst::Call(spawn_fn));
        self.out.instruction(&WInst::I32Const(0));
        self.out.instruction(&WInst::I32LtS);
        self.out.instruction(&WInst::If(BlockType::Empty));
        self.out.instruction(&WInst::I32Const(ALLOC_TRAP_CODE as i32));
        self.out.instruction(&WInst::Call(0));
        self.out.instruction(&WInst::Unreachable);
        self.out.instruction(&WInst::End);
        Ok(())
    }

    fn emit_join(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let task = inst.args[0];
        if self.env.threads {
            let ma = Self::mem_arg(3, 0, 0);
            let expected = self.scratch;
            self.out.instruction(&WInst::Block(BlockType::Empty));
            self.out.instruction(&WInst::Loop(BlockType::Empty));
            self.address(task, Value::Imm(0))?;
            self.out.instruction(&WInst::I64AtomicLoad(ma));
            self.out.instruction(&WInst::LocalTee(expected));
            self.out.instruction(&WInst::I64Eqz);
            self.out.instruction(&WInst::BrIf(1));
            self.address(task, Value::Imm(0))?;
            self.out.instruction(&WInst::LocalGet(expected));
            self.out.instruction(&WInst::I64Const(-1));
            self.out.instruction(&WInst::MemoryAtomicWait64(ma));
            self.out.instruction(&WInst::Drop);
            self.out.instruction(&WInst::Br(0));
            self.out.instruction(&WInst::End);
            self.out.instruction(&WInst::End);
        }
        self.address(task, Value::Imm(1))?;
        self.out
            .instruction(&WInst::I64Load(Self::mem_arg(3, 0, 0)));
        self.local_set(inst.dst)
    }

    fn emit_atomic(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        self.address(inst.args[0], inst.args[1])?;
        let ma = Self::mem_arg(3, 0, 0);
        match inst.target.as_str() {
            hi_mir::ATOMIC_GET => {
                self.out.instruction(&WInst::I64AtomicLoad(ma));
                self.local_set(inst.dst)
            }
            hi_mir::ATOMIC_SET => {
                self.push(inst.args[2])?;
                self.out.instruction(&WInst::I64AtomicStore(ma));
                if !inst.dst.is_none() {
                    self.out.instruction(&WInst::I64Const(0));
                    self.local_set(inst.dst)?;
                }
                Ok(())
            }
            hi_mir::ATOMIC_ADD => {
                self.push(inst.args[2])?;
                self.out.instruction(&WInst::I64AtomicRmwAdd(ma));
                self.local_set(inst.dst)
            }
            hi_mir::ATOMIC_CAS => {
                self.push(inst.args[2])?;
                self.push(inst.args[3])?;
                self.out.instruction(&WInst::I64AtomicRmwCmpxchg(ma));
                self.local_set(inst.dst)
            }
            other => Err(EncodeError::enc(format!("unknown wasm atomic {other:?}"))),
        }
    }

    /// Emits full `argv` block `[argc, ptr0, ptr1, ..., strings...]` via
    /// `args_sizes_get` + `args_get` (including `wasm64` window copy & pointer rebasing).
    fn emit_argv(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let argc = self.i32_locals;
        let size = self.i32_locals + 1;
        let idx = self.i32_locals + 2;
        let mem_idx = self.wasi_mem_idx();
        let &sizes_fn = self
            .env
            .sys_imports
            .get("args_sizes_get")
            .ok_or_else(|| EncodeError::enc("missing args_sizes_get import"))?;
        let &args_fn = self
            .env
            .sys_imports
            .get("args_get")
            .ok_or_else(|| EncodeError::enc("missing args_get import"))?;

        // 1. args_sizes_get(scratch, scratch + 4)
        self.push_scratch();
        self.push_scratch();
        self.out.instruction(&WInst::I32Const(4));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::Call(sizes_fn));
        self.out.instruction(&WInst::Drop);
        self.push_scratch();
        self.out
            .instruction(&WInst::I32Load(Self::mem_arg(2, 0, mem_idx)));
        self.out.instruction(&WInst::LocalSet(argc));
        self.push_scratch();
        self.out
            .instruction(&WInst::I32Load(Self::mem_arg(2, 4, mem_idx)));
        self.out.instruction(&WInst::LocalSet(size));

        // total bytes = align8(8 + per_arg * argc + size)
        let per_arg: i64 = if self.env.memory64 { 8 } else { 12 };
        let emit_total = |e: &mut Self| {
            e.out.instruction(&WInst::LocalGet(argc));
            e.out.instruction(&WInst::I64ExtendI32U);
            e.out.instruction(&WInst::I64Const(per_arg));
            e.out.instruction(&WInst::I64Mul);
            e.out.instruction(&WInst::LocalGet(size));
            e.out.instruction(&WInst::I64ExtendI32U);
            e.out.instruction(&WInst::I64Add);
            e.out.instruction(&WInst::I64Const(15));
            e.out.instruction(&WInst::I64Add);
            e.out.instruction(&WInst::I64Const(!7i64));
            e.out.instruction(&WInst::I64And);
        };
        let emit_mem_bytes = |e: &mut Self| {
            e.out.instruction(&WInst::MemorySize(0));
            if !e.env.memory64 {
                e.out.instruction(&WInst::I64ExtendI32U);
            }
            e.out.instruction(&WInst::I64Const(16));
            e.out.instruction(&WInst::I64Shl);
        };
        let exit_unless_grown = |e: &mut Self, is_m64: bool| {
            if is_m64 {
                e.out.instruction(&WInst::I64Const(-1));
                e.out.instruction(&WInst::I64Eq);
            } else {
                e.out.instruction(&WInst::I32Const(-1));
                e.out.instruction(&WInst::I32Eq);
            }
            e.out.instruction(&WInst::If(BlockType::Empty));
            e.out.instruction(&WInst::I32Const(ALLOC_TRAP_CODE as i32));
            e.out.instruction(&WInst::Call(0));
            e.out.instruction(&WInst::Unreachable);
            e.out.instruction(&WInst::End);
        };

        // 2. Reserve argv block in memory 0
        if self.env.threads && self.env.heap {
            self.out.instruction(&WInst::GlobalGet(1));
            self.out.instruction(&WInst::GlobalGet(0));
            self.out.instruction(&WInst::I64Sub);
            emit_total(self);
            self.out.instruction(&WInst::I64LtU);
            self.out.instruction(&WInst::If(BlockType::Empty));
            emit_total(self);
            self.out
                .instruction(&WInst::I64Const(self.env.scratch_reserve + 0xffff));
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::I64Const(16));
            self.out.instruction(&WInst::I64ShrU);
            self.emit_grow_shared();
            self.out.instruction(&WInst::End);
            self.out.instruction(&WInst::GlobalGet(0));
            self.local_set(inst.dst)?;
            self.out.instruction(&WInst::GlobalGet(0));
            emit_total(self);
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::GlobalSet(0));
        } else {
            if self.env.heap {
                self.out.instruction(&WInst::GlobalGet(0));
            } else {
                emit_mem_bytes(self);
            }
            self.local_set(inst.dst)?;
            let emit_missing = |e: &mut Self| -> Result<(), EncodeError> {
                e.push(inst.dst)?;
                emit_total(e);
                e.out.instruction(&WInst::I64Add);
                if e.env.heap {
                    e.out
                        .instruction(&WInst::I64Const(e.env.scratch_reserve));
                    e.out.instruction(&WInst::I64Add);
                }
                emit_mem_bytes(e);
                e.out.instruction(&WInst::I64Sub);
                Ok(())
            };
            emit_missing(self)?;
            self.out.instruction(&WInst::I64Const(0));
            self.out.instruction(&WInst::I64GtS);
            self.out.instruction(&WInst::If(BlockType::Empty));
            emit_missing(self)?;
            self.out.instruction(&WInst::I64Const(0xffff));
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::I64Const(16));
            self.out.instruction(&WInst::I64ShrU);
            if !self.env.memory64 {
                self.out.instruction(&WInst::I32WrapI64);
            }
            self.out.instruction(&WInst::MemoryGrow(0));
            exit_unless_grown(self, self.env.memory64);
            if self.env.heap {
                emit_mem_bytes(self);
                self.out
                    .instruction(&WInst::I64Const(self.env.scratch_reserve));
                self.out.instruction(&WInst::I64Sub);
                self.out.instruction(&WInst::GlobalSet(1));
            }
            self.out.instruction(&WInst::End);
            if self.env.heap {
                self.push(inst.dst)?;
                emit_total(self);
                self.out.instruction(&WInst::I64Add);
                self.out.instruction(&WInst::GlobalSet(0));
            }
        }

        // 3. Call args_get (on wasm64 via window memory 1 + memory.copy strings to memory 0)
        if self.env.memory64 {
            let emit_window_need = |e: &mut Self| {
                e.out.instruction(&WInst::LocalGet(argc));
                e.out.instruction(&WInst::I32Const(2));
                e.out.instruction(&WInst::I32Shl);
                e.out.instruction(&WInst::LocalGet(size));
                e.out.instruction(&WInst::I32Add);
                e.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
                e.out.instruction(&WInst::I32Add);
                e.out.instruction(&WInst::MemorySize(WASI_WINDOW_MEM));
                e.out.instruction(&WInst::I32Const(16));
                e.out.instruction(&WInst::I32Shl);
                e.out.instruction(&WInst::I32Sub);
            };
            emit_window_need(self);
            self.out.instruction(&WInst::I32Const(0));
            self.out.instruction(&WInst::I32GtS);
            self.out.instruction(&WInst::If(BlockType::Empty));
            emit_window_need(self);
            self.out.instruction(&WInst::I32Const(0xffff));
            self.out.instruction(&WInst::I32Add);
            self.out.instruction(&WInst::I32Const(16));
            self.out.instruction(&WInst::I32ShrU);
            self.out.instruction(&WInst::MemoryGrow(WASI_WINDOW_MEM));
            exit_unless_grown(self, false);
            self.out.instruction(&WInst::End);

            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::LocalGet(argc));
            self.out.instruction(&WInst::I32Const(2));
            self.out.instruction(&WInst::I32Shl);
            self.out.instruction(&WInst::I32Add);
            self.out.instruction(&WInst::Call(args_fn));
            self.out.instruction(&WInst::Drop);

            // memory.copy heap[base + 8 + 8*argc] <- window[WASI_SCRATCH + 4*argc]
            self.push(inst.dst)?;
            self.out.instruction(&WInst::LocalGet(argc));
            self.out.instruction(&WInst::I64ExtendI32U);
            self.out.instruction(&WInst::I64Const(3));
            self.out.instruction(&WInst::I64Shl);
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::I64Const(8));
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::LocalGet(argc));
            self.out.instruction(&WInst::I32Const(2));
            self.out.instruction(&WInst::I32Shl);
            self.out.instruction(&WInst::I32Add);
            self.out.instruction(&WInst::LocalGet(size));
            self.out.instruction(&WInst::MemoryCopy {
                src_mem: WASI_WINDOW_MEM,
                dst_mem: 0,
            });
        } else {
            // args_get(base + 8 + 8*argc, base + 8 + 12*argc)
            for scale in [8i64, 12i64] {
                self.push(inst.dst)?;
                self.out.instruction(&WInst::LocalGet(argc));
                self.out.instruction(&WInst::I64ExtendI32U);
                if scale == 8 {
                    self.out.instruction(&WInst::I64Const(3));
                    self.out.instruction(&WInst::I64Shl);
                } else {
                    self.out.instruction(&WInst::I64Const(12));
                    self.out.instruction(&WInst::I64Mul);
                }
                self.out.instruction(&WInst::I64Add);
                self.out.instruction(&WInst::I64Const(8));
                self.out.instruction(&WInst::I64Add);
                self.out.instruction(&WInst::I32WrapI64);
            }
            self.out.instruction(&WInst::Call(args_fn));
            self.out.instruction(&WInst::Drop);
        }

        // 4. Widen/rebase each 32-bit pointer into an i64 slot at base + 8 + 8*i
        self.out.instruction(&WInst::I32Const(0));
        self.out.instruction(&WInst::LocalSet(idx));
        self.out.instruction(&WInst::Block(BlockType::Empty));
        self.out.instruction(&WInst::Loop(BlockType::Empty));
        self.out.instruction(&WInst::LocalGet(idx));
        self.out.instruction(&WInst::LocalGet(argc));
        self.out.instruction(&WInst::I32GeU);
        self.out.instruction(&WInst::BrIf(1));

        self.push(inst.dst)?;
        self.out.instruction(&WInst::LocalGet(idx));
        self.out.instruction(&WInst::I64ExtendI32U);
        self.out.instruction(&WInst::I64Const(3));
        self.out.instruction(&WInst::I64Shl);
        self.out.instruction(&WInst::I64Add);
        if !self.env.memory64 {
            self.out.instruction(&WInst::I32WrapI64);
        }

        if self.env.memory64 {
            // base + ptr32 - (WASI_SCRATCH + 4*argc) + 8 + 8*argc = ptr32 + base + 4*argc + (8 - WASI_SCRATCH)
            self.out.instruction(&WInst::LocalGet(idx));
            self.out.instruction(&WInst::I32Const(2));
            self.out.instruction(&WInst::I32Shl);
            self.out.instruction(&WInst::I32Load(Self::mem_arg(
                2,
                WASI_SCRATCH as u64,
                WASI_WINDOW_MEM,
            )));
            self.out.instruction(&WInst::I64ExtendI32U);
            self.push(inst.dst)?;
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::LocalGet(argc));
            self.out.instruction(&WInst::I64ExtendI32U);
            self.out.instruction(&WInst::I64Const(2));
            self.out.instruction(&WInst::I64Shl);
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::I64Const(8 - WASI_SCRATCH));
            self.out.instruction(&WInst::I64Add);
        } else {
            self.push(inst.dst)?;
            self.out.instruction(&WInst::LocalGet(argc));
            self.out.instruction(&WInst::I64ExtendI32U);
            self.out.instruction(&WInst::I64Const(3));
            self.out.instruction(&WInst::I64Shl);
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::LocalGet(idx));
            self.out.instruction(&WInst::I64ExtendI32U);
            self.out.instruction(&WInst::I64Const(2));
            self.out.instruction(&WInst::I64Shl);
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::I32WrapI64);
            self.out
                .instruction(&WInst::I32Load(Self::mem_arg(2, 8, 0)));
            self.out.instruction(&WInst::I64ExtendI32U);
        }
        self.out
            .instruction(&WInst::I64Store(Self::mem_arg(3, 8, 0)));

        self.out.instruction(&WInst::LocalGet(idx));
        self.out.instruction(&WInst::I32Const(1));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalSet(idx));
        self.out.instruction(&WInst::Br(0));
        self.out.instruction(&WInst::End);
        self.out.instruction(&WInst::End);

        // 5. Store argc at [base + 0]
        self.push(inst.dst)?;
        if !self.env.memory64 {
            self.out.instruction(&WInst::I32WrapI64);
        }
        self.out.instruction(&WInst::LocalGet(argc));
        self.out.instruction(&WInst::I64ExtendI32U);
        self.out
            .instruction(&WInst::I64Store(Self::mem_arg(3, 0, 0)));
        Ok(())
    }

    // --- WASI Syscalls & Window Marshaling ---

    fn emit_sys(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let kind = inst.target.as_str();
        match kind {
            "exit" | "exit_group" => {
                let code = inst.args.first().copied().unwrap_or(Value::Imm(0));
                self.push_i32(code)?;
                self.out.instruction(&WInst::Call(0));
                self.out.instruction(&WInst::Unreachable);
                return Ok(());
            }
            "mbind" | "poll" => {
                if !inst.dst.is_none() {
                    self.out.instruction(&WInst::I64Const(NEG_ENOSYS));
                    self.local_set(inst.dst)?;
                }
                return Ok(());
            }
            "futex_wait" | "futex_wake" => return self.emit_futex(inst),
            "nanosleep" => return self.emit_nanosleep(inst),
            "getdents" => return self.emit_getdents(inst),
            _ => {}
        }

        let eff_kind = if kind == "environ" {
            if inst.args.len() <= 2 {
                "environ_sizes_get"
            } else {
                "environ_get"
            }
        } else {
            kind
        };

        let imp_key = wasi_import_for(eff_kind, inst.args.len())
            .ok_or_else(|| EncodeError::enc(format!("unknown wasm system call {kind:?}")))?;
        let &fn_idx = self
            .env
            .sys_imports
            .get(imp_key)
            .ok_or_else(|| EncodeError::enc(format!("missing WASI import for {kind:?}")))?;

        if let Some(params) = wasi_call_params(eff_kind) {
            return self.emit_wasi_call(inst, params, fn_idx);
        }

        let mem_idx = self.wasi_mem_idx();
        let n_loc = self.i32_locals;
        let c_loc = self.i32_locals + 1;

        let prepare_window = |e: &mut Self, a: usize, copy_in: bool| -> Result<(), EncodeError> {
            if !e.env.memory64 {
                return Ok(());
            }
            e.push(inst.args[a + 1])?;
            e.out.instruction(&WInst::I64Const(WASI_WINDOW_MAX as i64));
            e.push(inst.args[a + 1])?;
            e.out.instruction(&WInst::I64Const(WASI_WINDOW_MAX as i64));
            e.out.instruction(&WInst::I64LtU);
            e.out.instruction(&WInst::Select);
            e.out.instruction(&WInst::I32WrapI64);
            e.out.instruction(&WInst::LocalSet(n_loc));
            e.emit_grow_window();
            if copy_in {
                e.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
                e.push(inst.args[a])?;
                e.out.instruction(&WInst::LocalGet(n_loc));
                e.out.instruction(&WInst::MemoryCopy {
                    src_mem: 0,
                    dst_mem: WASI_WINDOW_MEM,
                });
            }
            Ok(())
        };
        let push_addr = |e: &mut Self, a: usize| -> Result<(), EncodeError> {
            if e.env.memory64 {
                e.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
                Ok(())
            } else {
                e.push_i32(inst.args[a])
            }
        };
        let push_len = |e: &mut Self, a: usize| -> Result<(), EncodeError> {
            if e.env.memory64 {
                e.out.instruction(&WInst::LocalGet(n_loc));
                Ok(())
            } else {
                e.push_i32(inst.args[a + 1])
            }
        };

        let result_off: Option<u64> = match eff_kind {
            "write" | "read" => {
                prepare_window(self, 1, eff_kind == "write")?;
                // iovec { buf, len } at scratch+0, count at scratch+8
                self.push_scratch();
                push_addr(self, 1)?;
                self.out
                    .instruction(&WInst::I32Store(Self::mem_arg(2, 0, mem_idx)));
                self.push_scratch();
                push_len(self, 1)?;
                self.out
                    .instruction(&WInst::I32Store(Self::mem_arg(2, 4, mem_idx)));

                self.push_i32(inst.args[0])?;
                self.push_scratch();
                self.out.instruction(&WInst::I32Const(1));
                self.push_scratch();
                self.out.instruction(&WInst::I32Const(8));
                self.out.instruction(&WInst::I32Add);
                Some(8)
            }
            "open" | "create" | "append" | "opendir" => {
                prepare_window(self, 0, true)?;
                self.out.instruction(&WInst::I32Const(WASI_PREOPEN));
                self.out.instruction(&WInst::I32Const(1)); // lookup_flags: SYMLINK_FOLLOW
                push_addr(self, 0)?;
                push_len(self, 0)?;
                let (oflags, rights, fdflags) = match eff_kind {
                    "create" => (WASI_CREATE_TRUNC, WASI_RIGHTS_WRITE, 0),
                    "append" => (WASI_CREATE, WASI_RIGHTS_WRITE, WASI_FD_APPEND),
                    "opendir" => (WASI_DIRECTORY, WASI_RIGHTS_READDIR, 0),
                    _ => (0, WASI_RIGHTS_READ, 0),
                };
                self.out.instruction(&WInst::I32Const(oflags));
                self.out.instruction(&WInst::I64Const(rights));
                self.out.instruction(&WInst::I64Const(rights));
                self.out.instruction(&WInst::I32Const(fdflags));
                self.push_scratch();
                self.out.instruction(&WInst::I32Const(8));
                self.out.instruction(&WInst::I32Add);
                Some(8)
            }
            "close" => {
                self.push_i32(inst.args[0])?;
                None
            }
            _ => {
                return Err(EncodeError::enc(format!(
                    "unsupported wasm system call {kind:?}"
                )));
            }
        };

        self.out.instruction(&WInst::Call(fn_idx));
        self.out.instruction(&WInst::LocalSet(c_loc));

        // Copy read bytes back from window memory 1 -> heap memory 0 on success.
        if self.env.memory64 && eff_kind == "read" {
            self.out.instruction(&WInst::LocalGet(c_loc));
            self.out.instruction(&WInst::I32Eqz);
            self.out.instruction(&WInst::If(BlockType::Empty));
            self.push(inst.args[1])?;
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.push_scratch();
            self.out
                .instruction(&WInst::I32Load(Self::mem_arg(2, 8, mem_idx)));
            self.out.instruction(&WInst::MemoryCopy {
                src_mem: WASI_WINDOW_MEM,
                dst_mem: 0,
            });
            self.out.instruction(&WInst::End);
        }

        if inst.dst.is_none() {
            return Ok(());
        }

        if let Some(off) = result_off {
            self.push_scratch();
            self.out
                .instruction(&WInst::I64Load32U(Self::mem_arg(2, off, mem_idx)));
            self.emit_translate_wasi_errno(c_loc);
            self.out.instruction(&WInst::LocalGet(c_loc));
            self.out.instruction(&WInst::I32Eqz);
            self.out.instruction(&WInst::Select);
        } else {
            self.emit_translate_wasi_errno(c_loc);
        }
        self.local_set(inst.dst)
    }

    /// Calls a parameter-table WASI import with full `wasm64` window layout &
    /// copying (`wasiIn` before call, `wasiOut` after success) and translates
    /// the returned WASI errno via the 77-byte Linux errno table.
    fn emit_wasi_call(
        &mut self,
        inst: &Inst,
        params: &[WasiParam],
        fn_idx: u32,
    ) -> Result<(), EncodeError> {
        let n_loc = self.i32_locals;
        let c_loc = self.i32_locals + 1;
        let cursor_loc = self.i32_locals + 2;

        let push_len = |e: &mut Self, p: WasiParam| -> Result<(), EncodeError> {
            if p.length >= 0 {
                e.push_i32(inst.args[p.length as usize])
            } else {
                e.out.instruction(&WInst::I32Const(p.size as i32));
                Ok(())
            }
        };

        let mut slots = vec![0u32; params.len()];
        let mut copy_back = false;
        if self.env.memory64 {
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::LocalSet(cursor_loc));
            let mut next_slot = cursor_loc + 1;
            for (i, &p) in params.iter().enumerate() {
                if p.buffer == WasiBufDir::Value {
                    continue;
                }
                slots[i] = next_slot;
                next_slot += 1;
                self.out.instruction(&WInst::LocalGet(cursor_loc));
                self.out.instruction(&WInst::LocalSet(slots[i]));
                self.out.instruction(&WInst::LocalGet(cursor_loc));
                push_len(self, p)?;
                self.out.instruction(&WInst::I32Const(7));
                self.out.instruction(&WInst::I32Add);
                self.out.instruction(&WInst::I32Const(!7i32));
                self.out.instruction(&WInst::I32And);
                self.out.instruction(&WInst::I32Add);
                self.out.instruction(&WInst::LocalSet(cursor_loc));
                copy_back |= p.buffer == WasiBufDir::Out;
            }
            self.out.instruction(&WInst::LocalGet(cursor_loc));
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::I32Sub);
            self.out.instruction(&WInst::LocalSet(n_loc));
            self.emit_grow_window();

            for (i, &p) in params.iter().enumerate() {
                if p.buffer != WasiBufDir::In {
                    continue;
                }
                self.out.instruction(&WInst::LocalGet(slots[i]));
                self.push(inst.args[p.operand as usize])?;
                push_len(self, p)?;
                self.out.instruction(&WInst::MemoryCopy {
                    src_mem: 0,
                    dst_mem: WASI_WINDOW_MEM,
                });
            }
        }

        for (i, &p) in params.iter().enumerate() {
            if p.operand < 0 && p.i64_ty {
                self.out.instruction(&WInst::I64Const(p.value as i64));
            } else if p.operand < 0 {
                self.out.instruction(&WInst::I32Const(p.value as i32));
            } else if p.buffer != WasiBufDir::Value && self.env.memory64 {
                self.out.instruction(&WInst::LocalGet(slots[i]));
            } else if p.i64_ty {
                self.push(inst.args[p.operand as usize])?;
            } else {
                self.push_i32(inst.args[p.operand as usize])?;
            }
        }

        self.out.instruction(&WInst::Call(fn_idx));
        self.out.instruction(&WInst::LocalSet(c_loc));

        if copy_back {
            self.out.instruction(&WInst::LocalGet(c_loc));
            self.out.instruction(&WInst::I32Eqz);
            self.out.instruction(&WInst::If(BlockType::Empty));
            for (i, &p) in params.iter().enumerate() {
                if p.buffer != WasiBufDir::Out {
                    continue;
                }
                self.push(inst.args[p.operand as usize])?;
                self.out.instruction(&WInst::LocalGet(slots[i]));
                push_len(self, p)?;
                self.out.instruction(&WInst::MemoryCopy {
                    src_mem: WASI_WINDOW_MEM,
                    dst_mem: 0,
                });
            }
            self.out.instruction(&WInst::End);
        }

        // Normalize WASI output buffers to the Linux struct layouts expected by `hi%stat`/`hi%clock`.
        if inst.target == "statx" {
            // WASI filestat (64B at buf): filetype:u8@16 (3=dir, 4=file), size:u64@32, mtim:u64@48.
            // Linux statx (256B at buf): stx_mode:u16@28, stx_size:u64@40, stx_mtime.tv_sec@64, tv_nsec@72.
            self.out.instruction(&WInst::LocalGet(c_loc));
            self.out.instruction(&WInst::I32Eqz);
            self.out.instruction(&WInst::If(BlockType::Empty));
            let push_buf = |e: &mut Self| -> Result<(), EncodeError> {
                e.push(inst.args[2])?;
                if !e.env.memory64 {
                    e.out.instruction(&WInst::I32WrapI64);
                }
                Ok(())
            };
            // Save mtim (offset 48) -> tv_sec at 64, tv_nsec at 72 BEFORE overwriting offset 40.
            push_buf(self)?;
            push_buf(self)?;
            self.out.instruction(&WInst::I64Load(Self::mem_arg(3, 48, 0)));
            self.out.instruction(&WInst::I64Const(1_000_000_000));
            self.out.instruction(&WInst::I64DivU);
            self.out.instruction(&WInst::I64Store(Self::mem_arg(3, 64, 0)));

            push_buf(self)?;
            push_buf(self)?;
            self.out.instruction(&WInst::I64Load(Self::mem_arg(3, 48, 0)));
            self.out.instruction(&WInst::I64Const(1_000_000_000));
            self.out.instruction(&WInst::I64RemU);
            self.out.instruction(&WInst::I64Store(Self::mem_arg(3, 72, 0)));

            // Copy size from offset 32 -> offset 40.
            push_buf(self)?;
            push_buf(self)?;
            self.out.instruction(&WInst::I64Load(Self::mem_arg(3, 32, 0)));
            self.out.instruction(&WInst::I64Store(Self::mem_arg(3, 40, 0)));

            // Map WASI filetype (u8@16: 3=dir->0o040000, 4=file->0o100000, else 0) -> stx_mode (u16@28).
            push_buf(self)?;
            self.out.instruction(&WInst::I32Const(0o040000));
            self.out.instruction(&WInst::I32Const(0o100000));
            self.out.instruction(&WInst::I32Const(0));
            push_buf(self)?;
            self.out.instruction(&WInst::I32Load8U(Self::mem_arg(0, 16, 0)));
            self.out.instruction(&WInst::I32Const(4));
            self.out.instruction(&WInst::I32Eq);
            self.out.instruction(&WInst::Select);
            push_buf(self)?;
            self.out.instruction(&WInst::I32Load8U(Self::mem_arg(0, 16, 0)));
            self.out.instruction(&WInst::I32Const(3));
            self.out.instruction(&WInst::I32Eq);
            self.out.instruction(&WInst::Select);
            self.out.instruction(&WInst::I32Store16(Self::mem_arg(1, 28, 0)));

            self.out.instruction(&WInst::End);
        } else if inst.target == "clock_gettime" {
            // WASI clock_time_get writes u64 nanoseconds at ts[0]; split into { tv_sec@0, tv_nsec@8 }.
            self.out.instruction(&WInst::LocalGet(c_loc));
            self.out.instruction(&WInst::I32Eqz);
            self.out.instruction(&WInst::If(BlockType::Empty));
            let push_ts = |e: &mut Self| -> Result<(), EncodeError> {
                e.push(inst.args[1])?;
                if !e.env.memory64 {
                    e.out.instruction(&WInst::I32WrapI64);
                }
                Ok(())
            };
            push_ts(self)?;
            push_ts(self)?;
            self.out.instruction(&WInst::I64Load(Self::mem_arg(3, 0, 0)));
            self.out.instruction(&WInst::I64Const(1_000_000_000));
            self.out.instruction(&WInst::I64RemU);
            self.out.instruction(&WInst::I64Store(Self::mem_arg(3, 8, 0)));

            push_ts(self)?;
            push_ts(self)?;
            self.out.instruction(&WInst::I64Load(Self::mem_arg(3, 0, 0)));
            self.out.instruction(&WInst::I64Const(1_000_000_000));
            self.out.instruction(&WInst::I64DivU);
            self.out.instruction(&WInst::I64Store(Self::mem_arg(3, 0, 0)));

            self.out.instruction(&WInst::End);
        }

        if inst.dst.is_none() {
            return Ok(());
        }
        self.emit_translate_wasi_errno(c_loc);
        self.local_set(inst.dst)
    }

    /// Lowers Linux-style 3-arg `getdents(fd, buf, len)` via WASI `fd_readdir(fd, buf, len, 0, &bufused)`,
    /// converting WASI `dirent` records (`24 + namlen` bytes) in-place into unpadded `linux_dirent64`
    /// records (`20 + namlen` bytes, strictly smaller so in-place conversion never overwrites unread input).
    fn emit_getdents(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let &fn_idx = self
            .env
            .sys_imports
            .get("fd_readdir")
            .ok_or_else(|| EncodeError::enc("missing fd_readdir import for getdents"))?;
        let n_loc = self.i32_locals;
        let c_loc = self.i32_locals + 1;
        let in_loc = self.i32_locals + 2;
        let out_loc = self.i32_locals + 3;
        let nam_loc = self.i32_locals + 4;
        let mem_idx = self.wasi_mem_idx();
        let m64 = self.env.memory64;
        if m64 {
            self.push_i32(inst.args[2])?;
            self.out.instruction(&WInst::LocalSet(n_loc));
            self.emit_grow_window();
        }
        self.push_i32(inst.args[0])?;
        if m64 {
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::LocalGet(n_loc));
        } else {
            self.push_i32(inst.args[1])?;
            self.push_i32(inst.args[2])?;
        }
        self.out.instruction(&WInst::I64Const(0)); // cookie = 0
        self.push_scratch();
        self.out.instruction(&WInst::I32Const(8));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::Call(fn_idx));
        self.out.instruction(&WInst::LocalSet(c_loc));

        self.out.instruction(&WInst::I32Const(0));
        self.out.instruction(&WInst::LocalSet(out_loc));

        self.out.instruction(&WInst::LocalGet(c_loc));
        self.out.instruction(&WInst::I32Eqz);
        self.out.instruction(&WInst::If(BlockType::Empty));

        self.push_scratch();
        self.out
            .instruction(&WInst::I32Load(Self::mem_arg(2, 8, mem_idx)));
        self.out.instruction(&WInst::LocalSet(n_loc));

        if m64 {
            self.push(inst.args[1])?;
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::LocalGet(n_loc));
            self.out.instruction(&WInst::MemoryCopy {
                src_mem: WASI_WINDOW_MEM,
                dst_mem: 0,
            });
        }

        // Convert WASI dirents in mem 0 at inst.args[1]..+n_loc to linux_dirent64 in place.
        let buf = inst.args[1];
        self.out.instruction(&WInst::I32Const(0));
        self.out.instruction(&WInst::LocalSet(in_loc));
        self.out.instruction(&WInst::Block(BlockType::Empty));
        self.out.instruction(&WInst::Loop(BlockType::Empty));

        // if in_loc + 24 > n_loc: break
        self.out.instruction(&WInst::LocalGet(in_loc));
        self.out.instruction(&WInst::I32Const(24));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalGet(n_loc));
        self.out.instruction(&WInst::I32GtU);
        self.out.instruction(&WInst::BrIf(1));

        // nam_loc = i32.load[mem0, offset=16](buf + in_loc)
        self.emit_buf_offset(buf, in_loc, 0)?;
        self.out.instruction(&WInst::I32Load(Self::mem_arg(0, 16, 0)));
        self.out.instruction(&WInst::LocalSet(nam_loc));

        // if in_loc + 24 + nam_loc > n_loc: break
        self.out.instruction(&WInst::LocalGet(in_loc));
        self.out.instruction(&WInst::I32Const(24));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalGet(nam_loc));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalGet(n_loc));
        self.out.instruction(&WInst::I32GtU);
        self.out.instruction(&WInst::BrIf(1));

        // reclen = 20 + nam_loc; store u16 LE at buf + out_loc + 16..17
        self.emit_buf_offset(buf, out_loc, 0)?;
        self.out.instruction(&WInst::LocalGet(nam_loc));
        self.out.instruction(&WInst::I32Const(20));
        self.out.instruction(&WInst::I32Add);
        self.out
            .instruction(&WInst::I32Store8(Self::mem_arg(0, 16, 0)));

        self.emit_buf_offset(buf, out_loc, 0)?;
        self.out.instruction(&WInst::LocalGet(nam_loc));
        self.out.instruction(&WInst::I32Const(20));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::I32Const(8));
        self.out.instruction(&WInst::I32ShrU);
        self.out
            .instruction(&WInst::I32Store8(Self::mem_arg(0, 17, 0)));

        // memory.copy(mem0, buf + out_loc + 19, mem0, buf + in_loc + 24, nam_loc)
        self.emit_buf_offset(buf, out_loc, 19)?;
        self.emit_buf_offset(buf, in_loc, 24)?;
        self.out.instruction(&WInst::LocalGet(nam_loc));
        if m64 {
            self.out.instruction(&WInst::I64ExtendI32U);
        }
        self.out.instruction(&WInst::MemoryCopy {
            src_mem: 0,
            dst_mem: 0,
        });

        // store NUL at buf + out_loc + 19 + nam_loc
        self.emit_buf_offset(buf, out_loc, 19)?;
        self.out.instruction(&WInst::LocalGet(nam_loc));
        if m64 {
            self.out.instruction(&WInst::I64ExtendI32U);
            self.out.instruction(&WInst::I64Add);
        } else {
            self.out.instruction(&WInst::I32Add);
        }
        self.out.instruction(&WInst::I32Const(0));
        self.out
            .instruction(&WInst::I32Store8(Self::mem_arg(0, 0, 0)));

        // in_loc += 24 + nam_loc
        self.out.instruction(&WInst::LocalGet(in_loc));
        self.out.instruction(&WInst::I32Const(24));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalGet(nam_loc));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalSet(in_loc));

        // out_loc += 20 + nam_loc
        self.out.instruction(&WInst::LocalGet(out_loc));
        self.out.instruction(&WInst::I32Const(20));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalGet(nam_loc));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::LocalSet(out_loc));

        self.out.instruction(&WInst::Br(0));
        self.out.instruction(&WInst::End); // loop
        self.out.instruction(&WInst::End); // block
        self.out.instruction(&WInst::End); // if c_loc == 0

        if inst.dst.is_none() {
            return Ok(());
        }
        self.out.instruction(&WInst::LocalGet(out_loc));
        self.out.instruction(&WInst::I64ExtendI32U);
        self.emit_translate_wasi_errno(c_loc);
        self.out.instruction(&WInst::LocalGet(c_loc));
        self.out.instruction(&WInst::I32Eqz);
        self.out.instruction(&WInst::Select);
        self.local_set(inst.dst)
    }

    fn emit_buf_offset(&mut self, buf: Value, off_i32_loc: u32, disp: i32) -> Result<(), EncodeError> {
        if self.env.memory64 {
            self.push(buf)?;
            self.out.instruction(&WInst::LocalGet(off_i32_loc));
            self.out.instruction(&WInst::I64ExtendI32U);
            self.out.instruction(&WInst::I64Add);
            if disp != 0 {
                self.out.instruction(&WInst::I64Const(i64::from(disp)));
                self.out.instruction(&WInst::I64Add);
            }
        } else {
            self.push_i32(buf)?;
            self.out.instruction(&WInst::LocalGet(off_i32_loc));
            self.out.instruction(&WInst::I32Add);
            if disp != 0 {
                self.out.instruction(&WInst::I32Const(disp));
                self.out.instruction(&WInst::I32Add);
            }
        }
        Ok(())
    }

    /// Lowers Linux-style `nanosleep(timespec_ptr)` via WASI `poll_oneoff` with a
    /// 48-byte `CLOCKID_MONOTONIC` relative subscription.
    fn emit_nanosleep(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let &fn_idx = self
            .env
            .sys_imports
            .get("poll_oneoff")
            .ok_or_else(|| EncodeError::enc("missing poll_oneoff import for nanosleep"))?;
        let n_loc = self.i32_locals;
        let c_loc = self.i32_locals + 1;
        let base_loc = self.i32_locals + 2;
        let mem_idx = self.wasi_mem_idx();
        if self.env.memory64 {
            self.out.instruction(&WInst::I32Const(96));
            self.out.instruction(&WInst::LocalSet(n_loc));
            self.emit_grow_window();
            self.out.instruction(&WInst::I32Const(WASI_SCRATCH as i32));
            self.out.instruction(&WInst::LocalSet(base_loc));
        } else {
            self.push_scratch();
            self.out.instruction(&WInst::LocalSet(base_loc));
        }

        // Zero 48-byte subscription header fields at base_loc + 0..48
        for off in (0..48u64).step_by(8) {
            self.out.instruction(&WInst::LocalGet(base_loc));
            self.out.instruction(&WInst::I64Const(0));
            self.out
                .instruction(&WInst::I64Store(Self::mem_arg(3, off, mem_idx)));
        }
        // clockid = 1 (MONOTONIC) at offset 16
        self.out.instruction(&WInst::LocalGet(base_loc));
        self.out.instruction(&WInst::I32Const(1));
        self.out
            .instruction(&WInst::I32Store(Self::mem_arg(2, 16, mem_idx)));
        // timeout = ts.tv_sec * 1_000_000_000 + ts.tv_nsec at offset 24
        self.out.instruction(&WInst::LocalGet(base_loc));
        self.push(inst.args[0])?;
        if !self.env.memory64 {
            self.out.instruction(&WInst::I32WrapI64);
        }
        self.out
            .instruction(&WInst::I64Load(Self::mem_arg(3, 0, 0)));
        self.out.instruction(&WInst::I64Const(1_000_000_000));
        self.out.instruction(&WInst::I64Mul);
        self.push(inst.args[0])?;
        if !self.env.memory64 {
            self.out.instruction(&WInst::I32WrapI64);
        }
        self.out
            .instruction(&WInst::I64Load(Self::mem_arg(3, 8, 0)));
        self.out.instruction(&WInst::I64Add);
        self.out
            .instruction(&WInst::I64Store(Self::mem_arg(3, 24, mem_idx)));

        // poll_oneoff(base, base + 48, 1, base + 80)
        self.out.instruction(&WInst::LocalGet(base_loc));
        self.out.instruction(&WInst::LocalGet(base_loc));
        self.out.instruction(&WInst::I32Const(48));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::I32Const(1));
        self.out.instruction(&WInst::LocalGet(base_loc));
        self.out.instruction(&WInst::I32Const(80));
        self.out.instruction(&WInst::I32Add);
        self.out.instruction(&WInst::Call(fn_idx));
        self.out.instruction(&WInst::LocalSet(c_loc));

        if inst.dst.is_none() {
            return Ok(());
        }
        self.emit_translate_wasi_errno(c_loc);
        self.local_set(inst.dst)
    }

    fn emit_futex(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if !self.env.threads {
            return Err(EncodeError::enc(format!(
                "wasm: {} requires wasi-threads (Features::THREADS)",
                inst.target
            )));
        }
        self.push_i32(inst.args[0])?;
        if inst.target == "futex_wait" {
            self.push(inst.args[1])?;
            self.out.instruction(&WInst::I64Const(-1));
            self.out
                .instruction(&WInst::MemoryAtomicWait64(Self::mem_arg(3, 0, 0)));
        } else {
            self.out.instruction(&WInst::I32Const(1));
            self.out
                .instruction(&WInst::MemoryAtomicNotify(Self::mem_arg(2, 0, 0)));
        }
        if inst.dst.is_none() {
            self.out.instruction(&WInst::Drop);
            return Ok(());
        }
        self.out.instruction(&WInst::I64ExtendI32U);
        self.local_set(inst.dst)
    }

    // --- SIMD128 Vector Loops ---

    fn emit_vector(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let prog = parse_vector_program(&inst.target)?;
        let acc = self.accumulator;
        let tmp = self.accumulator + 1;
        let scratch = self.scratch;

        if let Some(fd) = prog.fold() {
            let combine = match fd {
                "fadd" => WInst::F64Add,
                "fsub" => WInst::F64Sub,
                "fmul" => WInst::F64Mul,
                other => return Err(EncodeError::enc(format!("no SIMD128 fold {other:?}"))),
            };
            self.push(inst.a)?;
            self.out.instruction(&WInst::I64x2Splat);
            self.out.instruction(&WInst::LocalSet(acc));
            self.out.instruction(&WInst::I64Const(0));
            self.out.instruction(&WInst::LocalSet(scratch));
            self.out.instruction(&WInst::Block(BlockType::Empty));
            self.out.instruction(&WInst::Loop(BlockType::Empty));
            self.out.instruction(&WInst::LocalGet(scratch));
            self.push(inst.d)?;
            self.out.instruction(&WInst::I64Const(3));
            self.out.instruction(&WInst::I64Shl);
            self.out.instruction(&WInst::I64GeU);
            self.out.instruction(&WInst::BrIf(1));
            self.emit_simd_program(inst, &prog.steps, tmp)?;
            self.out.instruction(&WInst::LocalSet(tmp));
            self.out.instruction(&WInst::LocalGet(acc));
            self.out.instruction(&WInst::LocalGet(acc));
            self.out.instruction(&WInst::F64x2ExtractLane(0));
            for lane in 0..2u8 {
                self.out.instruction(&WInst::LocalGet(tmp));
                self.out.instruction(&WInst::F64x2ExtractLane(lane));
                self.out.instruction(&combine);
            }
            self.out.instruction(&WInst::F64x2ReplaceLane(0));
            self.out.instruction(&WInst::LocalSet(acc));
            self.out.instruction(&WInst::LocalGet(scratch));
            self.out.instruction(&WInst::I64Const(16));
            self.out.instruction(&WInst::I64Add);
            self.out.instruction(&WInst::LocalSet(scratch));
            self.out.instruction(&WInst::Br(0));
            self.out.instruction(&WInst::End);
            self.out.instruction(&WInst::End);
            self.out.instruction(&WInst::LocalGet(acc));
            self.out.instruction(&WInst::I64x2ExtractLane(0));
            return self.local_set(inst.dst);
        }

        let red = prog.reduction().map(str::to_owned);
        if let Some(ref r) = red {
            let lane = reduce_identity(r);
            let v = ((lane as u128) | ((lane as u128) << 64)) as i128;
            self.out.instruction(&WInst::V128Const(v));
            self.out.instruction(&WInst::LocalSet(acc));
        }

        self.push(inst.d)?;
        self.out.instruction(&WInst::I64Const(3));
        self.out.instruction(&WInst::I64Shl);
        self.out.instruction(&WInst::LocalSet(scratch));
        self.out.instruction(&WInst::Block(BlockType::Empty));
        self.out.instruction(&WInst::LocalGet(scratch));
        self.out.instruction(&WInst::I64Eqz);
        self.out.instruction(&WInst::BrIf(0));
        self.out.instruction(&WInst::Loop(BlockType::Empty));
        self.out.instruction(&WInst::LocalGet(scratch));
        self.out.instruction(&WInst::I64Const(16));
        self.out.instruction(&WInst::I64Sub);
        self.out.instruction(&WInst::LocalSet(scratch));
        if red.is_some() {
            self.out.instruction(&WInst::LocalGet(acc));
        } else {
            self.emit_simd_addr(inst.a)?;
        }
        match prog.kind.as_str() {
            "fill" => self.emit_simd_operand(inst, "c", tmp)?,
            "copy" => self.emit_simd_operand(inst, "x", tmp)?,
            _ => self.emit_simd_program(inst, &prog.steps, tmp)?,
        }
        if let Some(ref r) = red {
            let op = match r.as_str() {
                "add" => WInst::I64x2Add,
                "and" => WInst::V128And,
                "or" => WInst::V128Or,
                "xor" => WInst::V128Xor,
                other => return Err(EncodeError::enc(format!("no SIMD128 reduction {other:?}"))),
            };
            self.out.instruction(&op);
            self.out.instruction(&WInst::LocalSet(acc));
        } else {
            self.out
                .instruction(&WInst::V128Store(Self::mem_arg(0, 0, 0)));
        }
        self.out.instruction(&WInst::LocalGet(scratch));
        self.out.instruction(&WInst::I64Const(0));
        self.out.instruction(&WInst::I64Ne);
        self.out.instruction(&WInst::BrIf(0));
        self.out.instruction(&WInst::End);
        self.out.instruction(&WInst::End);

        if let Some(ref r) = red {
            for lane in 0..2u8 {
                self.out.instruction(&WInst::LocalGet(acc));
                self.out.instruction(&WInst::I64x2ExtractLane(lane));
            }
            let op = match r.as_str() {
                "add" => WInst::I64Add,
                "and" => WInst::I64And,
                "or" => WInst::I64Or,
                "xor" => WInst::I64Xor,
                _ => unreachable!(),
            };
            self.out.instruction(&op);
            return self.local_set(inst.dst);
        }
        Ok(())
    }

    fn emit_simd_addr(&mut self, base: Value) -> Result<(), EncodeError> {
        self.push(base)?;
        self.out.instruction(&WInst::LocalGet(self.scratch));
        self.out.instruction(&WInst::I64Add);
        if !self.env.memory64 {
            self.out.instruction(&WInst::I32WrapI64);
        }
        Ok(())
    }

    fn emit_simd_operand(&mut self, inst: &Inst, name: &str, tmp: u32) -> Result<(), EncodeError> {
        match name {
            "x" => {
                self.emit_simd_addr(inst.b)?;
                self.out
                    .instruction(&WInst::V128Load(Self::mem_arg(0, 0, 0)));
            }
            "y" => {
                self.emit_simd_addr(inst.c)?;
                self.out
                    .instruction(&WInst::V128Load(Self::mem_arg(0, 0, 0)));
            }
            "c" => {
                self.push(inst.c)?;
                self.out.instruction(&WInst::I64x2Splat);
            }
            s if s.starts_with('t') => {
                self.out.instruction(&WInst::LocalGet(tmp));
            }
            other => {
                let idx = vector_arg_index(other)
                    .ok_or_else(|| EncodeError::enc(format!("unknown SIMD operand {other:?}")))?;
                self.push(inst.args[idx])?;
                self.out.instruction(&WInst::I64x2Splat);
            }
        }
        Ok(())
    }

    fn emit_simd_program(
        &mut self,
        inst: &Inst,
        steps: &[VecStep],
        tmp: u32,
    ) -> Result<(), EncodeError> {
        if steps.is_empty() {
            return self.emit_simd_operand(inst, "x", tmp);
        }
        for (i, st) in steps.iter().enumerate() {
            if i > 0 {
                self.out.instruction(&WInst::LocalSet(tmp));
            }
            self.emit_simd_operand(inst, &st.a, tmp)?;
            match st.op.as_str() {
                "shl" => {
                    self.out.instruction(&WInst::I32Const(st.shift as i32));
                    self.out.instruction(&WInst::I64x2Shl);
                    continue;
                }
                "sar" => {
                    self.out.instruction(&WInst::I32Const(st.shift as i32));
                    self.out.instruction(&WInst::I64x2ShrS);
                    continue;
                }
                "fsqrt" => {
                    self.out.instruction(&WInst::F64x2Sqrt);
                    continue;
                }
                _ => {}
            }
            self.emit_simd_operand(inst, &st.b, tmp)?;
            let op = match st.op.as_str() {
                "add" => WInst::I64x2Add,
                "sub" => WInst::I64x2Sub,
                "mul" => WInst::I64x2Mul,
                "and" => WInst::V128And,
                "or" => WInst::V128Or,
                "xor" => WInst::V128Xor,
                "fadd" => WInst::F64x2Add,
                "fsub" => WInst::F64x2Sub,
                "fmul" => WInst::F64x2Mul,
                "fdiv" => WInst::F64x2Div,
                other => return Err(EncodeError::enc(format!("no SIMD128 lane op {other:?}"))),
            };
            self.out.instruction(&op);
        }
        Ok(())
    }

    // --- Terminators ---

    fn emit_term(&mut self, x: usize, t: &Term) -> Result<(), EncodeError> {
        match t.kind {
            TermKind::Branch => {
                let dst = self.cfg.as_ref().unwrap().succ[x][0];
                self.branch(x, dst)
            }
            TermKind::If => {
                let succs = self.cfg.as_ref().unwrap().succ[x].clone();
                if succs.len() == 1 {
                    return self.branch(x, succs[0]);
                }
                let (then_b, else_b) = (succs[0], succs[1]);
                if self.needs_br(x, then_b) {
                    self.push_cond(t.cmp, t.a, t.b)?;
                    let (d, _) = self.depth(x, then_b)?;
                    self.out.instruction(&WInst::BrIf(d));
                    return self.branch(x, else_b);
                }
                if self.needs_br(x, else_b) {
                    self.push_not_cond(t.cmp, t.a, t.b)?;
                    let (d, _) = self.depth(x, else_b)?;
                    self.out.instruction(&WInst::BrIf(d));
                    return self.branch(x, then_b);
                }
                self.push_cond(t.cmp, t.a, t.b)?;
                self.out.instruction(&WInst::If(BlockType::Empty));
                self.frames.push(Frame {
                    kind: FrameKind::If,
                    node: usize::MAX,
                });
                self.branch(x, then_b)?;
                self.out.instruction(&WInst::Else);
                self.branch(x, else_b)?;
                self.frames.pop();
                self.out.instruction(&WInst::End);
                Ok(())
            }
            TermKind::Return => {
                self.push(t.value)?;
                if self.is_entry {
                    self.out.instruction(&WInst::I32WrapI64);
                    self.out.instruction(&WInst::Call(0));
                    self.out.instruction(&WInst::Unreachable);
                } else {
                    self.out.instruction(&WInst::Return);
                }
                Ok(())
            }
            TermKind::Exit => {
                self.push(t.value)?;
                self.out.instruction(&WInst::I32WrapI64);
                self.out.instruction(&WInst::Call(0));
                self.out.instruction(&WInst::Unreachable);
                Ok(())
            }
        }
    }
}
