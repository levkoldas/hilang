# HILANG

**A proof-carrying, zero-GC, agent-first systems programming language where semantic facts survive from source text to machine code.**

> HILANG is not designed for human ergonomics. It is designed for **LLMs and AI coding agents** to generate, verify, and iterate on—trading human-friendly brevity for maximal explicitness, machine-checkable proofs, and compiler-consumable semantic contracts.

---

## Table of Contents

- [Why HILANG Exists: Built for LLMs, Not Humans](#why-hilang-exists-built-for-llms-not-humans)
- [What HILANG Looks Like](#what-hilang-looks-like)
- [Core Design Axioms (A1–A15)](#core-design-axioms-a1a15)
- [Concepts, Research Foundations, and Architecture](#concepts-research-foundations-and-architecture)
  - [Type Theory, Proofs, and Verification](#1-type-theory-proofs-and-verification)
  - [Deterministic Memory Without GC or RC](#2-deterministic-memory-without-gc-or-rc)
  - [Algebraic Effects, Handlers, and Resource Grades](#3-algebraic-effects-handlers-and-resource-grades)
  - [Security, Capabilities, and Protocols](#4-security-capabilities-and-protocols)
  - [Proof-Carrying Semantic Compiler and Backend](#5-proof-carrying-semantic-compiler-and-backend)
  - [Hermetic Content-Addressed Build System and Toolchain](#6-hermetic-content-addressed-build-system-and-toolchain)
  - [Specialized Domains and the 530-Pass Catalog (§§13–52)](#7-specialized-domains-and-the-530-pass-catalog-1352)
- [Current Implementation Status](#current-implementation-status)
  - [Verified Today](#verified-today)
  - [Explicit Scope Exclusions & Planned Work](#explicit-scope-exclusions--planned-work)
- [Quick Start](#quick-start)
- [Repository Layout](#repository-layout)
- [Documentation](#documentation)

---

## Why HILANG Exists: Built for LLMs, Not Humans

Every mainstream programming language is shaped by human cognitive limits. Because humans tire of writing boilerplate, get lost in nested annotations, and struggle to maintain formal invariants across refactors, human languages hide information behind type inference, implicit conversions, ambient side effects, garbage collectors, and unchecked programmer promises ("undefined behavior").

Those compromises are expensive:
- **Systems languages (C, C++)** achieve peak machine-code speed by relying on undefined behavior, aliasing assumptions, and manual invariants that compilers cannot prove and programmers routinely violate.
- **Safe managed languages** eliminate memory errors by paying runtime costs—tracing garbage collectors, reference counting, write barriers, safepoints, and dynamic bounds checks.
- **Proof assistants (Lean, Coq, Agda, Idris)** give mathematical certainty, but are traditionally treated as too verbose and cognitively demanding for everyday systems software.

**HILANG is an experiment built on a different premise:**

> **LLMs can absorb extreme syntactic and semantic complexity—and actively perform better when invariants are explicit and machine-checked.**

When an LLM writes software, the bottleneck is not typing speed or annotation verbosity; it is **hallucination, silent invariant drift, and unverified assumptions**. A language engineered specifically for LLM generation reverses every traditional language-design trade-off:

1. **Unbounded explicitness over ergonomic shorthand (Axiom A1).** An LLM can emit dependent indices, `0`/`1`/`ω` multiplicities, preconditions, postconditions, effect rows, semiring resource grades, termination metrics, capability tokens, information-flow labels, algebraic laws, and representation hints on every function without fatigue. Every inferred fact can be written down explicitly.
2. **High cognitive complexity is acceptable—even desirable—when every annotation is checked.** Humans struggle to track dependent types, linear ownership, algebraic effects, SMT refinements, and cost semirings simultaneously. LLMs paired with a strict kernel and solver loop do not need to "hold it all in their head": the compiler emits structured JSON diagnostics, proof states, counterexample models, and `--explain` traces that tighten the generation loop until the kernel admits the module.
3. **Zero wasted annotations: every semantic fact reaches the backend (Axiom A9).** In HILANG, specifications are not passive comments stripped after type checking. Refinements prove bounds checks and overflow checks redundant; QTT linearity proves alias freedom and in-place reuse; effect rows act as exact mod/ref summaries; algebraic `@[law]` theorems feed the e-graph optimizer; and grades act as the pass manager's optimization objective.
4. **No compatibility baggage.** HILANG has no backwards-compatibility policy, no legacy ABI shims, no deprecated syntax, and no dual code paths. Every choice is held to a single rule: **yield the most optimal verified machine code**, with zero undefined behavior, zero GC/RC, and zero runtime dispatch for anything knowable at compile time.

C obtains fast binaries through undefined behavior and programmer promises. HILANG obtains them through **checked, proof-carrying facts**.

---

## What HILANG Looks Like

### 1. Real Executable HILANG Today

From [`benchmarks/matmul.hi`](benchmarks/matmul.hi) — linear array updates (`1 a : Array Int`), checked arithmetic (`+`, `*`) alongside explicit modular wrapping operators (`+%`, `*%`), and `requires`/`ensures` contracts that eliminate bounds checks in the backend:

```hilang
module bench::matmul where

  total fn fillA (1 a : Array Int) (i : Int) (total_n : Int) (seed : Int) : Array Int
    ensures len(result) = len(a)
    = if total_n ≤ i then a else fillA (array_set a i (((i *% 7) +% seed) & 63)) (i + 1) total_n seed

  total fn dot (a : Array Int) (b : Array Int) (row : Int) (col : Int) (k : Int) (n : Int) (acc : Int) : Int
    requires 0 ≤ row ∧ row < n ∧ 0 ≤ col ∧ col < n ∧ 0 ≤ k ∧ n * n ≤ len(a) ∧ n * n ≤ len(b)
    = if n ≤ k then acc
      else dot a b row col (k + 1) n (acc +% (array_get a (row * n + k) *% array_get b (k * n + col)))
```

From [`testdata/search.hi`](testdata/search.hi) — length-indexed dependent vectors (`Vect n a`), linear ownership (`1 Vect n Int`), termination metrics (`decreases n`), and row-polymorphic algebraic effects (`! {state<Counter>, exn<Nat>}`):

```hilang
module example::search where

effect Counter { get : Nat; inc : () -> () }
effect NotFound { miss : () -> a }

data Vect (n : Nat) (a : Type) where
  Nil : Vect 0 a
  Cons : a -> 1 Vect n a -> Vect (n+1) a

total fn find (xs : 1 Vect n Int) (key : ω Int)
    : (Nat + Nat) ! {state<Counter>, exn<Nat>}
  decreases n
  = match xs with
    | Nil => throw 0
    | Cons y ys =>
        let c ← get
        inc ()
        if y ≡ key then pure (inl 0)
        else match find ys key with
          | inl i => pure (inl (i + 1))
          | inr e => throw (e + 1)
```

### 2. The Maximal Annotation Surface (Why Humans Wouldn't Write This by Hand)

From [`docs/spec/implementation.md`](docs/spec/implementation.md) §3.4 — a single function signature combining dependent types, QTT multiplicities, SMT refinements, erased proofs, hardware capabilities, linear session endpoints, information flow, constant-time enforcement, effect rows, resource grades, representation hints, and solver policy. No human wants to author this manually; an LLM can generate, verify, and refine every line with compiler feedback:

```text
@[simp, law(search_sound), repr[sentinel(n)],
  opt[inline_if(c ≤ 8), branchless_if(c ≤ 6), unroll(c), cold(throw)]]
total binarySearch
  {n : Nat}                                          -- dependent length index
  (xs  : 1 {v : Vect n Int | Sorted v})              -- linear ownership + SMT refinement
  (key : ω Int)                                      -- unrestricted multiplicity
  (lo  : {l : Nat | l < n})                          -- precondition discharged by prover/SMT
  (hi  : {h : Nat | lo ≤ h ∧ h < n})                 -- precondition
  (0 sorted : Sorted xs)                             -- erased proof (0 runtime bytes, optimizer fact)
  (0 ord    : LawfulOrd Int)                         -- erased lawful dictionary
  (1 dev    : cap<MMIO(0x1000), R, 0>)               -- linear unforgeable device capability
  (1 sess   : sess ClientServer)                     -- linear session endpoint
  (secret?  : Label ∈ {Public, Secret})              -- information-flow label
  requires lo ≤ hi                                   -- contract precondition
  ensures  out.2 ≡ xs                                -- contract postcondition
  decreases hi - lo                                  -- termination metric
  termination_by hi - lo                             -- well-founded recursion measure
  decreasing_by omega                                -- kernel-checked termination tactic
  allocation ≤ 0                                     -- static no-allocation theorem
  stack ≤ 1 + ⌈log₂(hi - lo + 1)⌉                    -- bounded stack frames
  no_race, no_syscall, constant_time(secret?)        -- effect exclusions & CT mode
  flow{{ key: Public ⇒ out.index: Public }}           -- checked noninterference contract
  ->^{state<Counter>, exn<Miss> | e}                 -- open Koka-style effect row
     _{c | c ≤ ⌈log₂ (hi - lo + 1)⌉}                 -- Granule-style cost grade
     @[abi(sysv), align(16), target(x86_64|aarch64|riscv64)]
     (1 out :
        { v : (Found xs key + Miss)
        | (v = Miss ⇒ key ∉ slice xs lo hi)
        ∧ (v = F i _ ⇒ lo ≤ i.val ∧ i.val < hi ∧ index xs i ≡ key) }
        ⊗ (1 xs' : {v : Vect n Int | v ≡ xs})
        ⊗ (1 sess' : sess ClientServer))
  proof_budget 5000, solver both, hint[midpoint_lt]
```

---

## Core Design Axioms (A1–A15)

Every compiler pass, IR layer, and verification gate enforces 15 non-negotiable design axioms ([`docs/spec/specification.md`](docs/spec/specification.md) §0.5):

| # | Axiom | Guarantee |
|---|---|---|
| **A1** | **Agent-first explicitness** | Unambiguous, arbitrarily explicit syntax; all inferred facts writable; structured JSON diagnostics (`--json`) and `--explain` API. |
| **A2** | **Total by default** | Functions must be provably terminating unless `partial` / `div` is declared; termination metrics checked by the kernel. |
| **A3** | **No undefined behavior** | Overflow, out-of-bounds, division by zero, stale references, and uninitialized reads are statically excluded or trap deterministically (`hi_trap`, exit codes 64–79). |
| **A4** | **Proof irrelevance and erasure** | Multiplicity-`0` proofs have zero runtime representation, yet survive as checked optimizer facts until `check-erasure`. |
| **A5** | **Quantitative type theory** | Every binder carries multiplicity `0` (erased), `1` (linear), or `ω` (unrestricted). Ownership is a type fact. |
| **A6** | **Algebraic effects with rows** | Effects are declared, row-polymorphic, and user-handled; the absence of an effect is also a checked theorem. |
| **A7** | **Refinements plus kernel proofs** | In-process certificate-producing provers + optional dual external SMT solvers (Z3 & cvc5, hard error on disagreement); small kernel replays every certificate. |
| **A8** | **Grades are first-class** | Cost, stack depth, allocation, footprint, timing, energy, and domain grades form ordered semirings consumed by the pass manager. |
| **A9** | **Contracts reach the backend** | No pass may silently drop semantic annotations; preconditions, ranges, and laws flow directly into MIR/LIR optimizations. |
| **A10** | **Effects are the mod/ref summary** | Declared effect rows give exact read/write/clobber bounds; no conservative "opaque call clobbers everything". |
| **A11** | **Hermetic, content-addressed everything** | Sources, flags, target CPU features, proofs, queries, and outputs are addressed by BLAKE2b-256 over canonical RFC 8949 CBOR. |
| **A12** | **Verifiable artifacts** | Every binary embeds `.note.hilang.manifest` (ELF) or `hilang.manifest` (Wasm) carrying proofs, pass logs, grades, target CPU, SBOM, and SLSA v1.1 provenance. |
| **A13** | **No GC, no RC** | Emitted binaries contain no garbage collector, no reference counting, no write barriers, no finalizers, and no safepoints—verified directly on emitted ELF/Wasm sections. |
| **A14** | **One exact machine** | Every build targets one exact `(triple, --target-cpu)` with zero runtime CPU-feature detection, zero multi-versioning/IFUNC, zero `PT_INTERP`, and zero `DT_NEEDED`. |
| **A15** | **The binary over the compiler** | `--opt` defaults to `4`. Optimizations and fixpoints run with principled convergence and explicit `ResourceBudget` bounds rather than cutting corners for compile time. |

---

## Concepts, Research Foundations, and Architecture

HILANG synthesizes results from type theory, formal verification, programming-language semantics, compiler optimization, and build systems into a single end-to-end typed pipeline. None of these traditions is new in isolation; HILANG's contribution is **connecting them inside one proof-carrying IR** so that proofs, refinements, multiplicities, effect rows, and grades reinforce one another all the way to machine code.

### 1. Type Theory, Proofs, and Verification

- **Dependent Types & Small Trusted Kernel** *(drawing from Lean 4, Coq, Agda)*:
  - Dependent `Π`/`Σ` telescopes, universe hierarchy (`Type u`, `Prop`, strictly proof-irrelevant `SProp` with linear-`Prop` elimination safety), inductive type families (`Vect n a`, `Fin n`), Normalization-by-Evaluation (NbE) conversion, and Miller pattern unification for implicit arguments.
  - The trusted kernel (`internal/core`: `9,571` LOC across core checking files, staying under the §8.1 `<10,000` LOC ceiling) re-checks types, proof terms, QTT linearity, effect rows, termination metrics, and erasure—with **zero SMT solver calls inside the kernel**.
- **Tactics & Inductive Data Proofs** *(drawing from Lean 4)*:
  - Kernel-replayed tactics: `induction`, `cases`, `simp` (with smart unfolding of total recursive definitions and congruence by substitution), `omega`, `refl`, `exact`, and `auto`.
  - Used throughout `std/` to prove list fusion and sorting soundness (`sort_permutes`, `sort_sorted`), persistent-map lookup laws, run-length codec round trips, LTL monitor soundness, sparse-tensor laws, quantization bounds, consensus quorum intersection, and transaction isolation laws.
- **Refinement Types & Dual-Solver Trust** *(drawing from Liquid Haskell, F\*)*:
  - Liquid-style refinement types `{v : T | φ}`, `requires`/`ensures` contracts, ghost measures, and decidable bounded quantifiers (`∀ i < N`, `∃ i : Fin N` instantiated up to 64 elements).
  - **In-process certificate provers (trusted, pure Go)**: exact Fourier–Motzkin with Farkas certificates over ℚ, the **Omega test** with Chvátal–Gomory cuts and integer case splits for integer completeness (`internal/presburger`), product sign lemmas, and **BDDs** for bit-vector equivalence (`internal/bv`).
  - **External dual SMT cross-checking**: out-of-process Z3 and cvc5 over SMT-LIB2 (`--solver=z3|cvc5|both`, zero cgo, deterministic 5s per-obligation timeout). Disagreement between solvers or with the in-process prover is a hard compile error; `--strict` fails if requested external solvers are absent.
- **Totality & Termination Checking** *(drawing from Lean 4, Idris 2, size-change termination)*:
  - Structural size-change descent across constructors and mutual-recursion SCCs, plus lexicographic linear ranking metrics (`decreases`, `termination_by`, `decreasing_by`) checked under call-site path conditions.
  - Exhaustive pattern-match compilation with coverage and reachability checks.
- **Higher-Rank Polymorphism & Zero-Cost Type Classes** *(drawing from Dunfield–Krishnaswami bidirectional typing, Haskell/Lean)*:
  - Rank-n polymorphic types (`∀ a. T`), explicit type application (`f @T`), and polymorphic lambdas specialized at compile time with zero boxed closures.
  - Coherent `structure`, `class`, and `instance` declarations (overlapping instances rejected at declaration time) resolved during elaboration and monomorphized into direct calls with zero runtime dictionaries.
- **Hygienic Macros & Deterministic Comptime**:
  - Hygiene-preserving quote/unquote macro expansion with preserved source spans, plus fuel-bounded pure compile-time evaluation hashed into the CORE digest.

### 2. Deterministic Memory Without GC or RC

- **Quantitative Type Theory (QTT)** *(drawing from Idris 2, Dependent Linear Type Theory)*:
  - Every binder is annotated `0` (erased proof/index), `1` (linearly owned), or `ω` (unrestricted). Two-phase linear array borrows allow reading `array_get a j` before consuming `a` in `array_set a i ...`.
- **Linear Drop, Region Arenas, and FP² In-Place Reuse** *(drawing from RustBelt, Perceus/FP² without RC, region calculi)*:
  - Deterministic deallocation only: linear last-use release (`lifetime-place`, `linear-drop-insert`), whole-region arena mark-and-reset (`region-arena`, `region-reset-place`) backed by a single `mmap` reservation, and in-place functional updates (`inplace-update`, `fp2-inplace`) proven directly from linear types rather than runtime refcounts.
  - **Enforced by binary audit**: `pkg/manifest` inspects emitted ELF segments/symbols and Wasm type sections directly (`verifyNoGCRC`) to guarantee zero GC/RC/write-barrier/safepoint artifacts (A13).
- **Zero-Cost Algebraic Data Representations**:
  - `unbox` (single-field structs/wrappers compile to their field), `tag-minimize` (enums compile to bare tags), `sentinel-repr` (`@[repr(sentinel, n)]` encodes empty options with an uninhabited integer proved by refinement), and `packed` (`@[repr(packed, b)]` packs tag and proved-range fields into a single machine word).
- **Generational References** *(drawing from Vale)*:
  - Non-linear aliasing without GC via `std::genref` with epoch monotonicity proofs (`generational-ref`) and static check elimination where the reference cannot have been freed (trapping with exit code 79 if stale).
- **Checked vs. Modular Integer Semantics** *(choices.md C1, C2)*:
  - 64-bit two's complement `Int` where `+`, `-`, `*`, unary `-`, `/`, `%`, and `pow` are checked (trapping with exit codes 74/76 unless proven safe by refinements or range analysis, in which case the check is erased completely), while `+%`, `-%`, `*%` provide explicit non-trapping modular arithmetic.

### 3. Algebraic Effects, Handlers, and Resource Grades

- **Row-Polymorphic Algebraic Effects** *(drawing from Koka, Plotkin & Pretnar, Xie & Leijen ICFP 2021, Dependent Effect Systems 2026)*:
  - Open and closed effect rows (`! {state<Counter>, exn<Nat> | ρ}`), parameterised effects and handlers (`handler h (s : S) : E`), answer-type refinement, modal effect isolation, and parallel effect handlers.
  - **Compile-time Generalized Evidence Passing (`core.LowerEffects`)**: handlers are resolved statically after defunctionalization. Tail-resumptive clauses inline directly in place with zero continuation allocation; parameterised handler state lives in a single activation cell; non-tail, multishot, and abortive clauses lower to defunctionalized continuations and selective yield bubbling—with **no reserved handler-environment register** on any ISA.
  - Unhandled `throw` compiles to a cold exit jump with zero unwinding tables; `Io` lowers to direct Linux/WASI syscalls with a static 64 KiB `.bss` stdout buffer.
- **First-Class Semiring Grades & Coeffects** *(drawing from Granule, ICFP 2026 unified graded types)*:
  - Built-in ordered semirings for computational cost (`c ≤ ...`), stack depth (`stack ≤ ...`), allocation (`allocation ≤ 0`), memory footprint, code size (`@[size(n)]`), worst-case execution time (`wcet-report`), energy, bandwidth, and agent reliability grades.
  - Grades are checked by the kernel, verified against the interpreter (`hitest --mode cost`), and emitted into the artifact manifest.

### 4. Security, Capabilities, and Protocols

- **Linear Session Types** *(drawing from linear-logic session calculi)*:
  - Linear channel endpoints (`sess`), protocol duality checking, progress verification, and channel buffer lowering (`session-lower`) trapping cleanly on full/empty violations (exit codes 72/73).
- **Unforgeable Capabilities & Revocable Typestate** *(drawing from CHERI, PLDI 2026 revocable capabilities)*:
  - No ambient authority for MMIO devices, interrupts, or RISC-V SBI (`cap<SBI>`, `cap<MMIO(...), R|W|X>`). Capabilities cannot be forged, are threaded linearly, and are completely erased at code generation (`core.EraseCapabilities`).
- **Information-Flow Control & Constant-Time Compilation**:
  - `Public ≤ Secret` security lattice (`flow{{ ... }}`), implicit-flow tracking, noninterference re-verified after optimization rounds (`flow-check-ir`), and `@[constant_time]` enforcement (`ct-branchless` if-conversion + `ct-restrict` forbidding secret-dependent branches, addresses, divisions, or non-CT calls).
- **Control-Flow Integrity**:
  - Backend-certified `cf-protect` with x86-64 CET `endbr64` landing pads (`+ibt`) and shadow-stack ELF property claims (`+shstk`).

### 5. Proof-Carrying Semantic Compiler and Backend

- **CORE Mid-End (Pre-Erasure)**:
  - Proof-driven bounds-check elimination (`bce`), checked-to-wrapping arithmetic rewriting, linear in-place array updates (`inplace-update`), contract specialization (`contract-specialize`), guarded multi-versioning (`pre-minversion`), per-effect state fusion (`effect-fuse`), capability stripping (`cap-strip`), `@[law]` algebraic data rewrites (`proof-rewrite`), and `check-erasure`.
- **Polyhedral Loop Model** *(drawing from Polly, Polygeist, MLIR Linalg, LOOPer)*:
  - Because HILANG's refinement logic is Presburger arithmetic, affine loop bounds are already polyhedral specifications: `poly-lift`, `poly-schedule` (tile/fuse/interchange/skew with Omega-test legality proofs), and `poly-extract`.
- **Custom Semantic SSA Backend (`internal/backend`)**:
  - **Persistent, Versioned E-Graphs & Equality Saturation** *(drawing from egg, egglog, DialEgg, Tamagoyaki 2026, Versioned E-Graphs PLDI 2026, E-Path CFG saturation)*: shared base e-graphs with compaction hysteresis, CAS-persisted extraction plans, law-directed rewrites, and grade-guided cost extraction.
  - **BDD-Proven Superoptimization & SIMD Synthesis** *(drawing from Souper, STOKE, Minotaur OOPSLA 2024)*: enumerative straight-line and SIMD lane synthesis filtered on samples and proven bit-exact by BDDs (SSE2, AVX2 4-lane `ymm`, NEON, Wasm SIMD128).
  - **SSA Optimization Suite**: whole-module component-decomposed inlining, natural-loop LICM with preheader insertion, Memory SSA mod/ref & load elimination, interval range analysis with threshold widening, dominator SCCP, effect-aware GVN/PRE, induction-variable analysis, loop unrolling, self tail-call elimination, profile-guided optimization (`hilang.profile`), tensor kernel recognition, instruction scheduling, and effect-directed hot/cold block layout—all governed by cycle-guarded convergence and explicit `ResourceBudget` telemetry.
  - **Register Allocation**: call- and clobber-aware live-interval linear scan (O1–O3) and deterministic PBQP reductions with R1/R2/RN rules (O4), move coalescing, constant rematerialization, independent FP register allocation, and deletion-witness equation validation (`regalloc_check.go`).
  - **Translation Validation & Machine-Code Lifting** *(drawing from CompCert, CakeML, Alive2)*: value-graph bisimulation (`internal/vg`), digest-bound `ReflCert` claim checkers (`(beforeHash, afterHash)`), uncached verification (`ReflCert.VerifyUncached`), and `golang.org/x/arch` machine-code decoding + lifting back into value graphs (`mcvalidate.go`).
- **Exact-Machine Target Codegen (`internal/codegen`)**:
  - Pure-Go deterministic writers for **Linux static PIE ELF64** (zero `PT_INTERP`, zero `DT_NEEDED`, DWARF 5, `.eh_frame`, GNU CPU/CET properties, `.note.hilang.manifest`), **freestanding bare-metal ELF + raw `.bin`/Intel `.hex` firmware images** (generated `_start`, IDT/interrupt stubs, COM1 UART), **WebAssembly (`wasm32-wasi`, `wasm64-wasi`)**, **eBPF (`bpfel-unknown-none`)**, plus selectable textual **LLVM IR (`--backend=llvm`)** compiled via `llc`/`ld.lld`.
  - Exact CPU feature selection via `--target-cpu=native|<level>[,+feat|-feat]` (`popcnt`, `lzcnt`, `bmi1`, `bmi2`, `avx2`, `ibt`, `shstk`, plus AArch64 `lse`/`cssc` and RISC-V `zba`/`zbb`/`zicond` in the encoders).

### 6. Hermetic Content-Addressed Build System and Toolchain

- **Content-Addressed Query Engine & `hibuild`** *(drawing from rustc/Salsa, Build Systems à la Carte, Bazel REAPI v2, Buck2, Nix)*:
  - Pure memoized compiler queries and build actions keyed by BLAKE2b-256 of canonical CBOR (`inputs`, `outputs`, `tools`, `env`, `platform` including resolved CPU features, `flags`). No build identity; byte-identical across `GOMAXPROCS`, environment variables, and relocated paths.
  - Starlark `BUILD.hi` planner (`hi_library`, `hi_binary`, `hi_test`, `action`), relocatable zstd-compressed CAS, persistent `hic --worker` daemons, Linux namespace (`pivot_root`) + seccomp sandboxing, and `hibuild serve` REAPI v2 gRPC/HTTP remote cache & execution server.
- **Full Developer & Agent Toolchain (55 `cmd/hi*` Binaries)**:
  - Core tools: `hic` (compiler driver, `--emit=elf|obj|asm|llvm|check|qasm|r1cs|plonk|verilog|spirv|proverif|p4|...`), `hibuild`, `hils` (LSP with proof-state hover, inlay hints, ghost/proof semantic tokens), `hidap` (native Linux `ptrace` + DWARF 5 debugger with virtual `Proof`/`EffectRow`/`Grade`/`Region` scopes from the binary manifest, plus interpreter fallback), `hitest` (unit, golden, cross, differential, property+shrinking, coverage-guided fuzz, metamorphic, repro, kernel, cost, A/B ablation, perf, conformance, and 52 domain suites), `hifmt`, `hilint` (with `--fix`), `hidoc`, `hirepl`, `himanifest` (`verify --strict`, `show`), and `hiboot`.
  - Plus **44 specialized domain tools** (`hiagent`, `hiagentsec`, `hiams`, `hicert`, `hicgra`, `hicodec`, `hicomponent`, `hideploy`, `hidistributed`, `hidqc`, `hifair`, `hifed`, `hiftqc`, `higrad`, `hihls`, `hilineage`, `himath`, `himodel`, `himon`, `hinet`, `hineuro`, `hionline`, `hiparallel`, `hiparse`, `hipersistent`, `hipim`, `hiprob`, `hiproof`, `hiproto`, `hiprov`, `hiquant`, `hirate`, `hirepo`, `hirt`, `hisecure`, `hisem`, `hishader`, `hishift`, `hisync`, `hisynth`, `hitee`, `hitx`, `hiwasmfx`, `hizk`).
- **Supply Chain & Release Verification**:
  - `hibuild release` / `./scripts/release.sh` produces reproducible toolchain bundles, `std-manifest.json`, CycloneDX 1.5 SBOMs, and SLSA v1.1 provenance attestations verified by `hibuild verify-release`.

### 7. Specialized Domains and the 530-Pass Catalog (§§13–52)

Beyond the core frontend (20 passes), CORE mid-end (14 passes), and native backend (41 passes), HILANG specifies and registers **453 domain passes** across 40 specialized research domains (`docs/spec/implementation.md` §§13–52, implemented under `internal/domains/` and exercised by `hitest --domains`):

| Category | Domains & Capabilities Covered |
|---|---|
| **Systems, Memory & Hardware** | Polyhedral loop nests (§13.1), cache-conscious AoS-to-SoA / NUMA / prefetch placement (§13.3), io_uring zero-copy & poll-vs-interrupt I/O (§13.5), hardware safety / MTE / CHERI / CFI (§13.6, §21), verified binary formats & device drivers (§22), unikernels & feature variability (§24), CXL tiered memory & safety-critical tool qualification (§26), energy-aware scheduling (§30), mixed-criticality real-time EDF-VD & algebraic stream-rate types (§38), verified CGRA mapping (§40), analog/mixed-signal & hybrid synchronous systems (§42), and verified High-Level Synthesis (HLS) to Verilog/RTL (§52). |
| **Concurrency, Distributed & Networking** | Structured concurrency & cancellation (§21), weak-memory refinement (§24), verified dataflow & processing-in-memory (§25), verified P4 in-network packet pipelines & mechanism design (§28), QoS-aware edge placement & normative institutions (§29), typed erasure-coded storage (§33), typed transactions & isolation-level verification (§47), and verified distributed consensus & fault-model transformers (§50). |
| **Verification, Security & Cryptography** | Separation logic & resource analysis / AARA (§16), ZK circuits (`r1cs`, `plonk`, `ivc`), FHE & MPC lowering (§17), temporal LTL monitoring & runtime shields (§19), software diversity, Wasm/eBPF lowering & supply-chain provenance (§20), secure compilation & declarative constraint solving (§22), trustworthy optimized debugging (§26), proof-aware repositories (§28), verifier-grounded proof search & content-addressed formal artifacts (§31), confidential computing enclaves / TEEs (§35), WasmFX typed continuations (§37), verified cryptographic protocols / ProVerif lowering (§44), verified synthesis from examples/sketches/grammars (§48), and verified parsers & parser–printer round trips (§51). |
| **ML, AI, Probabilistic & Agents** | Verified automatic differentiation (`ad-lower`, §15), causal structural models & certified neural networks (`qnn-milp`, §23), sparse tensor formats (`Coo`/`Csr`, §25), BDI agents & grammar-constrained typed LLM interaction (§27), typed federated learning & differential privacy (§32), typed shader pipelines / SPIR-V (§35), sound mixed-precision quantization & distributed DNN parallelization (§36), measure-theoretic probabilistic programming & sound inference (§39), neuromorphic / spiking neural network compilation (§41), fairness & explainability contracts (§45), typed agent control & prompt-injection-resistant tool use (§46), and certified robustness under distribution shift (§49). |
| **Data Structures & Algorithms** | Typed relational tables & fused queries (§21), bitemporal data (`Valid`/`Tx` time, §30), competitive-ratio types for online algorithms & language-integrated semiring provenance (§33), lawful compressed data types & certified persistent data structures (§34). |
| **Quantum Computing** | Quantum circuit compilation & OpenQASM 3 lowering (§17), fault-tolerant surface-code & magic-state distillation (§32), and distributed quantum compilation / quantum-network protocols (§43). |

> **Transparency on verification depth:** The mechanizable core (CORE kernel type/proof/QTT/effect/termination checks, Presburger/Omega certificates, BDD bit-vector equivalence, SSA/regalloc/machine-code translation validation, manifest replay, and executable targets/artifact emitters such as ELF, Wasm, eBPF, OpenQASM 3, R1CS/PLONKish, Verilog, SPIR-V, ProVerif, P4) is verified end-to-end. The specialized domain passes across §§13–52 act as dedicated static verifiers, obligation extractors, DFG/trace analyzers, and artifact emitters over a typed view of the program—they are **not** claimed to be independent Coq/Lean formalizations of every research paper cited in §§13–52.

---

## Current Implementation Status

All status figures below are machine-verified live by `hitest --mode conformance` (see [`docs/reference/conformance-audit.md`](docs/reference/conformance-audit.md)).

### Verified Today

| Area | Verified Status |
|---|---|
| **Compiler Host** | Pure Go (`CGO_ENABLED=0`, Go 1.27), static reproducible builds, zero cgo dependencies (`go.mod`). |
| **Trusted Kernel (§8.1)** | **9,571 LOC** across core kernel checking files (`< 10,000` LOC ceiling; `30,350` LOC total non-test `internal/core`); zero SMT calls inside the kernel; full accept/reject kernel corpus passes. |
| **Pass Inventory** | **530 / 530 passes registered**: `20` frontend, `14` core mid-end, `453` domain, `41` backend, `2` normatively declined (`rdma-lower`, `nic-offload`). All 186 reject fixtures rejected cleanly. |
| **Toolchain & Stdlib** | **55** reproducible `cmd/hi*` binaries (verified for `--help`, `--version`, `--json`, unknown-flag exit codes) and **82** embedded `std/*.hi` modules with kernel-checked proofs & laws. |
| **Conformance Audit** | **24 conformant**, **0 partial**, **2 excluded by scope**, **0 audit failures**. |
| **Active Execution Matrix** | N-way differential execution verified across:<br>• `x86_64-unknown-linux-gnu` (`x86-64`, `x86-64-v2`, `x86-64-v3`, `native`, `+ibt`, `+shstk`)<br>• `x86_64-unknown-none-elf` (freestanding ELF/bin/hex + in-process emulator, COM1 UART, IDT interrupts, vector 78 halt)<br>• `wasm32-wasi` & `wasm64-wasi` (executed under Node WASI)<br>• `bpfel-unknown-none` (RFC 9669 verifier + in-process eBPF VM)<br>• `--backend=llvm` (textual LLVM IR + `llc`/`ld.lld`) |
| **Strict Manifest Verification** | Live `himanifest verify --strict` passes across Linux ELF, freestanding ELF, Wasm32, Wasm64, and eBPF; tampered artifacts and forged digests rejected; zero GC/RC/PT_INTERP/DT_NEEDED verified on emitted binaries. |
| **Reproducibility** | Byte-identical rebuilds verified across `GOMAXPROCS`, `TZ`/`LANG`, and relocated source paths for active targets and all 55 host binaries. |
| **Performance & Benchmarks** | 5 matched HILANG/C/Rust kernels (`benchmarks/`: `array_reduce`, `bitops_hash`, `collatz`, `fib_iter`, `matmul`) verified for identical results across `hilang-O4`, `hilang-O0`, `hilang-llvm`, `clang -O3`, `gcc -O3`, and `rustc -O3`; 12-pass per-pass A/B ablation & ~2.9×–3.1× geomean speedup (`--opt=4` over `--opt=0`). |
| **Release & Provenance** | Reproducible release bundles with SHA-256/BLAKE2b-256 digests, CycloneDX 1.5 SBOM, and SLSA v1.1 provenance (`hibuild release` / `verify-release`). |

### Explicit Scope Exclusions & Planned Work

The following areas are explicitly documented as outside current verified execution scope rather than claimed complete:

1. **Full self-hosting compiler & bootstrap chain** (`cmd/hiboot`, [`docs/spec/specification.md`](docs/spec/specification.md) §10 Phase 14): Only the HI0 constant-evaluator stage (`testdata/bootstrap/eval0.hi`) is differentially self-hosted; the pure-Go compiler remains canonical.
2. **ARM64 (`aarch64`) and RISC-V (`riscv64`) live execution matrix** (§5, §10 Phases 10–11): Instruction encoders and unit tests (`encode_aarch64_isa_test.go`, `encode_riscv_isa_test.go`) are implemented and passing, but end-to-end QEMU/hardware execution verification is currently excluded from the active CI matrix.
3. **Hardware NIC/RDMA offload passes**: `nic-offload` and `rdma-lower` are the 2 passes normatively declined (`none`) on current targets.
4. **External SMT solvers (`z3`, `cvc5`)**: Invoked automatically over SMT-LIB2 when installed on `PATH` (`--solver=both` / `--strict`); on hosts without `z3`/`cvc5`, default compilation uses the in-process certificate-producing Presburger/Omega/BDD provers replayed by the kernel.

---

## Quick Start

### Prerequisites

- **Required:** Go `1.27+` (Linux x86-64 for native execution, `ptrace` DAP, and Linux sandbox tests)
- **Optional (for full CI gates):** `node` (Wasm32/Wasm64 WASI execution), `z3` and `cvc5` (dual external SMT verification), `clang`, `gcc`, `rustc`, `llc`, `ld.lld` (comparative benchmarks & LLVM backend), `iverilog`, `spirv-tools`, `openqasm3` (domain artifact checks)

### Build, Compile, and Verify

```bash
# Build all 55 reproducible static CLI binaries into dist/bin/
make build

# Compile a HILANG program to a static PIE x86-64 Linux ELF (no libc, no GC)
./dist/bin/hic --strict --emit elf --target x86_64-unknown-linux-gnu -o /tmp/fact testdata/fact.hi

# Independently verify the binary's embedded proof manifest, pass chain, and no-GC/RC contract
./dist/bin/himanifest verify --strict /tmp/fact

# Run the full Go test suite and check generated pass-inventory freshness
make vet generate-check test

# Run additional verification gates
make verify-manifests   # Strict manifest verification across ELF, freestanding, Wasm32/64, eBPF, LLVM
make test-cross         # Cross-target differential execution
make test-domains       # All 52 executable domain suites
make test-ab            # 12-pass backend A/B ablation gate
make test-perf          # Comparative HILANG vs C/Rust/LLVM benchmarks
make repro              # Reproducibility gate across GOMAXPROCS, env, and paths
make conformance        # Live conformance audit gate
make release            # Reproducible release bundle + CycloneDX SBOM + SLSA provenance
```

---

## Repository Layout

```text
.
├── README.md                    # Flagship repository overview (this file)
├── Makefile                     # Build, test, benchmark, conformance, and release targets
├── go.mod / go.sum              # Pure-Go (zero cgo) module definition
├── cmd/hi*/                     # 55 standalone CLI binaries
├── internal/
│   ├── syntax/                  # Lexer, Pratt parser, CST, layout, hygienic macros, formatter
│   ├── core/                    # CORE AST, trusted kernel (9,571 LOC), elaboration, QTT, effects, mid-end
│   ├── presburger/              # In-process Fourier–Motzkin + Farkas + Omega-test prover
│   ├── bv/                      # In-process BDD bit-vector equivalence solver
│   ├── solver/                  # Out-of-process Z3 / cvc5 SMT-LIB2 bridge
│   ├── cert/ & vg/              # Digest-bound ReflCert chains & value-graph translation validator
│   ├── passes/                  # 530-pass inventory, registry, and generator (passes.json)
│   ├── domains/                 # 80+ domain packages covering §§13–52
│   ├── backend/                 # Custom semantic SSA backend (e-graph, PBQP, superopt, encoders, mcvalidate)
│   ├── codegen/ & link/         # Static PIE ELF, freestanding, Wasm, eBPF, DWARF, LLVM IR emitter
│   ├── query/ & build/          # Content-addressed query engine, Starlark hibuild, sandbox, REAPI v2
│   ├── lsp/ & dap/              # Language Server Protocol & native ptrace Debug Adapter Protocol
│   ├── toolkit/                 # Shared CLI framework, JSON diagnostics, 55-tool dispatch
│   └── verify/                  # Differential suites, x86-64 freestanding emulator, eBPF VM, perf, audit, release
├── pkg/
│   ├── api/                     # Stable Go embedding API for agent tooling
│   ├── hash/                    # BLAKE2b-256 & canonical CBOR helpers
│   └── manifest/                # Embedded artifact manifest extractor & independent verifier
├── std/                         # 82 embedded HILANG standard library modules (*.hi)
├── benchmarks/                  # Matched HILANG, C, and Rust benchmark kernels
├── testdata/                    # Golden, kernel accept/reject, cross-target, and domain fixtures
├── scripts/                     # Release automation (release.sh)
└── docs/                        # Organized specifications, architecture docs, and generated audits
```

---

## Documentation

All documentation lives under [`docs/`](docs/README.md):

- **[Documentation Index](docs/README.md)** — Reading guide and layout overview.
- **Specifications (`docs/spec/`):**
  - **[Formal Specification v1.0](docs/spec/specification.md)** — Normative axioms, EBNF surface grammar, CORE formal semantics, memory model, ABIs/ELF/freestanding formats, CLI/LSP/DAP/build contracts, verification gates, and stdlib baseline.
  - **[Design Manifesto & 530-Pass Catalog](docs/spec/implementation.md)** — Full research foundation (47 foundational sources + 2026 addendum) and authoritative pass definitions across §§4.3–4.4 and §§13–52.
  - **[Implementation Choices (C1–C16)](docs/spec/choices.md)** — Normative record of integer semantics, trap exit codes, syntax reconciliation, solver trust, effect lowering, CBOR/BLAKE2b encodings, register files, entry ABI, arrays, Schubfach float formatting, interrupts/SBI, and higher-rank polymorphism.
- **Architecture (`docs/architecture/`):**
  - **[Native Semantic Backend](docs/architecture/backend.md)** — Deep technical documentation of `internal/backend`, CPU feature selection, SSA IR, e-graph/superoptimizer pipeline, register allocation, machine-code validation, linking, and DWARF.
- **Generated References (`docs/reference/`):**
  - **[Pass Classification](docs/reference/pass-classification.md)** — Machine-generated classification of all 530 passes (`go generate ./internal/passes`).
  - **[Conformance Audit](docs/reference/conformance-audit.md)** — Live-verified conformance matrix (`hitest --mode conformance`).
