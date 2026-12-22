# HILANG Documentation

This directory holds all normative specifications, compiler architecture notes, and machine-generated verification references for **HILANG**.

## Directory Structure

```text
docs/
├── README.md                          # This documentation index
├── spec/
│   ├── specification.md               # Formal language & compiler specification (v1.0)
│   ├── implementation.md              # Design manifesto, research synthesis & 529-pass catalog
│   └── choices.md                     # Normative implementation-defined choices registry (C1–C23)
├── architecture/
│   └── backend.md                     # Native semantic SSA backend (crates/hi-mir, hi-encode, hi-codegen)
└── reference/
    ├── pass-classification.md         # Generated 529-pass mechanism inventory (crates/hi-domains)
    └── conformance-audit.md           # Generated live conformance audit matrix (hitest)
```

## Reading Guide

### Specifications (`docs/spec/`)
- **[specification.md](spec/specification.md)** — The formal v1.0 construction contract: design axioms (A1–A15), lexical & concrete EBNF grammar, CORE type theory and abstract machine, proof kernel & certificates, grade algebra, sessions & capabilities, no-GC/no-RC memory model, Rust 2024 23-crate compiler architecture, target ABIs & ELF/freestanding formats, 54-tool CLI/LSP/DAP/build contracts, verification gates, and standard library baseline.
- **[implementation.md](spec/implementation.md)** — The comprehensive design manifesto and research foundation: 47 foundational research citations (§2), the 2026 state-of-the-art addendum (§11), and the authoritative 529-pass catalog across frontend (§4.3), mid-end/backend (§4.4), and 40 specialized verification & compilation domains (§§13–52). Parsed directly by `crates/hi-domains/src/spec.rs` and verified byte-for-byte against `crates/hi-domains/src/passes.json` and `docs/reference/pass-classification.md` via `make generate-check`.
- **[choices.md](spec/choices.md)** — Authoritative record of all implementation-defined decisions (C1–C23): checked vs. wrapping 64-bit integer semantics, trap exit codes, surface syntax reconciliation, in-process & external SMT solver integration (out-of-process SMT-LIB2), effect-handler evidence passing, canonical CBOR/BLAKE2b-256 encodings, instance resolution, register files, entry ABI & I/O buffering, element-typed arrays, Schubfach float formatting, freestanding interrupts & SBI, higher-rank polymorphism, eBPF programs, memory-mapped I/O, C foreign functions, the closure ABI, and proper tail calls.

### Compiler Architecture (`docs/architecture/`)
- **[backend.md](architecture/backend.md)** — Deep dive into the native backend (`crates/hi-mir`, `crates/hi-encode`, `crates/hi-codegen`): exact-machine CPU feature selection, defunctionalization & evidence lowering, CORE mid-end, arena memory & unboxed/packed/sentinel data representations, SSA IR, e-graph & superoptimizer optimization pipeline, call-aware linear-scan & PBQP register allocation, machine-code validation, threads/atomics, domain artifact emitters, PGO, tensor kernels, and ELF/Wasm/eBPF/DWARF code generation.

### Generated References (`docs/reference/`)
- **[pass-classification.md](reference/pass-classification.md)** — Machine-generated classification of all 529 registered compiler passes (`frontend`, `core`, `domain`, `backend`, `none`) and their backing Rust crates (`crates/hi-*`). Verify synchronization with `make generate-check`.
- **[conformance-audit.md](reference/conformance-audit.md)** — Machine-generated, live-verified conformance audit mapping axioms A1–A15 and core specification sections to implementation files, tests, kernel LOC counts, and live strict verification checks across active targets. Regenerate with `hitest --suite . --mode conformance --update`. Checks that depend on local solvers, emulators or benchmark results are reported in full by the command; the portable document leaves those requirements partial.
