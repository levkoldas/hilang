//! `hi-dap` — State-of-the-Art Debug Adapter Protocol (DAP) Implementation for HILANG.
//!
//! Architecture:
//! - [`protocol`]: DAP JSON-RPC wire types and `Content-Length` framing
//! - [`adapter`]: Stateful DAP [`Adapter`], [`serve_stdio`], [`serve_tcp`], [`serve_io`], and in-memory [`DapSession`]
//! - [`native`]: Native Linux `ptrace` + DWARF 5 debugger (`x86_64` and `aarch64`) via `nix::sys::ptrace`, `gimli`, and `object`
//! - [`debuginfo`]: ELF64 + DWARF 5 (`.debug_info`, `.debug_line`, `.debug_loclists`, `.debug_rnglists`) and `.eh_frame` CFI unwinder
//! - [`interp_backend`]: MIR reference interpreter backend (`hi_mir::interpret_with_hook`) with graceful automatic fallback
//! - [`scopes`]: HILANG Virtual Manifest Scopes (`Proof`, `EffectRow`, `Grade`, `Region`) extracted from `.note.hilang.manifest`
//! - [`eval`]: HILANG watch / REPL / condition / logpoint expression evaluator

pub mod adapter;
pub mod debuginfo;
pub mod eval;
pub mod interp_backend;
pub mod native;
pub mod protocol;
pub mod scopes;
pub mod session;

pub use adapter::{Adapter, DapSession, Options, serve_io, serve_stdio, serve_tcp, serve_tcp_once};
pub use debuginfo::{Abi, EntryPoint, Frame, FunctionInfo, InlinedCall, LineRow, ProgramInfo};
pub use eval::{DVal, HitCondition, LogTemplate, base_type, eval_bool, eval_expr, eval_string, parse_expr};
pub use interp_backend::InterpSession;
pub use native::{AttachConfig, NativeConfig, NativeLaunchError, native_supported};
pub use protocol::{
    AttachArgs, Breakpoint, Capabilities, DapError, DataBreakpoint, DataBreakpointAccessType,
    DataBreakpointInfo, Event, LaunchArgs, LaunchInfo, ProtocolMessage, Response, Scope,
    ScopeGroup, Source, StackFrame, ThreadInfo, Variable, WireMessage, frame_bytes, read_message,
    read_raw_frame, write_frame,
};
pub use scopes::{HiModule, empty_virtual_scopes};
pub use session::{
    DataBreakpointSpec, DebugSession, ExitState, OutputEvent, OutputSink, StepMode, StopState,
    attach, launch, read_debug_info,
};
