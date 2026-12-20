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
│   └── backend.md                     # Native semantic SSA backend (internal/backend)
└── reference/
    ├── pass-classification.md         # Generated 529-pass mechanism inventory (go generate)
    └── conformance-audit.md           # Generated live conformance audit matrix (hitest)
```

## Reading Guide

### Specifications (`docs/spec/`)
- **[specification.md](spec/specification.md)** — The formal v1.0 construction contract: design axioms (A1–A15), lexical & concrete EBNF grammar, CORE type theory and abstract machine, proof kernel & certificates, grade algebra, sessions & capabilities, no-GC/no-RC memory model, compiler architecture, target ABIs & ELF/freestanding formats, 55-tool CLI/LSP/DAP/build contracts, verification gates, and standard library baseline.
- **[implementation.md](spec/implementation.md)** — The comprehensive design manifesto and research foundation: 47 foundational research citations (§2), the 2026 state-of-the-art addendum (§11), and the authoritative 529-pass catalog across frontend (§4.3), mid-end/backend (§4.4), and 40 specialized verification & compilation domains (§§13–52). Parsed directly by `go generate ./internal/passes` to generate `internal/passes/passes.json` and `docs/reference/pass-classification.md`.
- **[choices.md](spec/choices.md)** — Authoritative record of all implementation-defined decisions (C1–C23): checked vs. wrapping 64-bit integer semantics, trap exit codes, surface syntax reconciliation, in-process & external SMT solver integration (zero cgo), effect-handler evidence passing, canonical CBOR/BLAKE2b-256 encodings, instance resolution, register files, entry ABI & I/O buffering, element-typed arrays, Schubfach float formatting, freestanding interrupts & SBI, higher-rank polymorphism, eBPF programs, memory-mapped I/O, C foreign functions, the closure ABI, and proper tail calls.

### Compiler Architecture (`docs/architecture/`)
- **[backend.md](architecture/backend.md)** — Deep dive into `internal/backend`: exact-machine CPU feature selection, defunctionalization & evidence lowering, CORE mid-end, arena memory & unboxed/packed/sentinel data representations, SSA IR, e-graph & superoptimizer optimization pipeline, call-aware linear-scan & PBQP register allocation, machine-code validation, threads/atomics, domain artifact emitters, PGO, tensor kernels, and ELF/Wasm/eBPF/DWARF code generation.

### Generated References (`docs/reference/`)
- **[pass-classification.md](reference/pass-classification.md)** — Machine-generated classification of all 529 registered compiler passes (`frontend`, `core`, `domain`, `backend`, `none`) and their backing Go packages. Regenerate with `go generate ./internal/passes`.
- **[conformance-audit.md](reference/conformance-audit.md)** — Machine-generated, live-verified conformance audit mapping axioms A1–A15 and core specification sections to implementation files, tests, kernel LOC counts, and live strict verification checks across active targets. Regenerate with `hitest --suite . --mode conformance --update`. Checks that depend on local solvers, emulators or benchmark results are reported in full by the command; the portable document leaves those requirements partial.
