//! Content-addressed store and concurrent single-flight memoized query engine
//! shared by the HILANG compiler and build tool.
//!
//! # Architecture
//! - [`Key`], [`Evidence`], [`Result`] ([`QueryResult`]), and [`evidence_key`]:
//!   canonical CBOR query addressing and dependency provenance.
//! - [`Store`]: lock-free-read sharded `DashMap` blob & ref store with optional
//!   atomic disk persistence (`dir/objects/<hex>`, `dir/refs/<hex>`) and
//!   BLAKE2b-256 integrity verification on every disk read.
//! - [`Engine`] & [`Context`]: type-safe query registry, single-flight
//!   deduplication across `rayon` workers, automatic thread-local nested
//!   dependency recording, and local + cross-thread cycle rejection.
//! - [`tool_id`] & [`tool_store`]: deterministic executable identity from ELF
//!   `.note.gnu.build-id` (or executable BLAKE2b-256 digest) and per-build cache
//!   under `$XDG_CACHE_HOME/hilang/<tool_id>` or `$HOME/.cache/hilang/<tool_id>`.

pub mod engine;
pub mod key;
pub mod store;
pub mod toolid;

pub use engine::{Context, Engine, QueryError, QueryHandler};
pub use key::{Evidence, Key, QueryResult, Result, evidence_key};
pub use store::{Store, StoreError};
pub use toolid::{
    parse_elf_gnu_build_id, tool_cache_dir_with, tool_id, tool_id_from_bytes,
    tool_id_from_executable, tool_key, tool_store, try_tool_id,
};
