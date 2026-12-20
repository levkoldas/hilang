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
  - [Specialized Domains and the 529-Pass Catalog (§§13–52)](#7-specialized-domains-and-the-529-pass-catalog-1352)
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
3. **Zero wasted annotations: every semantic fact reaches the backend (Axiom A9).** In HILANG, specifications are not passive comments stripped after type checking. Refinements prove bounds checks and overflow checks redundant; QTT linearity, with the uniqueness the kernel establishes for the linear values no other binding reaches, proves alias freedom and in-place reuse; effect rows act as exact mod/ref summaries; algebraic `@[law]` theorems feed the e-graph optimizer; and grades act as the pass manager's optimization objective.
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

From [`testdata/maximal_signature.hi`](testdata/maximal_signature.hi), the normative example of [`docs/spec/implementation.md`](docs/spec/implementation.md) §3.4 — signatures combining a class constraint, QTT multiplicities, dependent refinements, contracts, a kernel-checked termination proof, measured stack and allocation bounds, effect exclusions, solver policy, information flow, constant-time enforcement, tuples, hardware capabilities, linear session endpoints, effect rows, effectful arrows and an optimizer law. This is the whole fixture; the test suite parses, kernel-checks, compiles and runs it. No human wants to author this manually; an LLM can generate, verify, and refine every line with compiler feedback:

```hilang
module example::maximal_signature where

  effect Chan { send : Int -> Int; recv : Int -> Int }
  effect Device { give : 1 cap<MMIO(0x1000), W> -> Int -> Int }
  protocol ClientServer { client : !Int.end; server : ?Int.end }

  class Ordered (a : Type) where
    le : a -> a -> Bool

  instance : Ordered Int where
    le x y = x ≤ y

  @[law] theorem add_zero (x : Int) : x + 0 = x := by { omega }

  /// Binary search: a class constraint (specialized away), an unrestricted
  /// key, dependent refinements that prove every array access in bounds,
  /// termination over the halved interval and a logarithmic stack bound.
  total fn search
      [Ordered a]                                        // class constraint, specialized away
      (xs  : Array a)                                    // borrowed array
      (key : ω a)                                        // unrestricted multiplicity
      (lo  : {l : Int | 0 ≤ l})                          // refinement
      (hi  : {h : Int | lo ≤ h ∧ h ≤ len(xs)})           // dependent refinement: no bounds check
      : Int
    requires lo ≤ hi                                     // precondition
    ensures result ≥ -1                                  // postcondition
    termination_by hi - lo                               // well-founded measure
    decreasing_by omega                                  // kernel-checked decrease
    stack ≤ 1 + ⌈log₂(hi - lo + 1)⌉, allocation ≤ 0      // measured resource bounds
    no_alloc, no_syscall, no_race                        // effect exclusions
    proof_budget 5000, solver kernel                     // solver policy
    = if hi ≤ lo then -1
      else
        let mid = lo + (hi - lo) / 2 in
        let x = array_get xs mid in
        if le key x then (if le x key then mid else search xs key lo mid)
        else search xs key (mid + 1) hi

  /// The index is public although the secret flows into the result.
  total fn locate (xs : Array Int) (key : Int) (secret : Int) : Int ** Bool
    flow { secret : Secret ⇒ result.1 : Public }, constant_time(secret)
    = let i = search xs key 0 (array_len xs) in (i, secret > 0)

  /// A unique read-write device capability, attenuated to write-only
  /// before use, and a linear session endpoint.
  total fn signal
      (1 dev : cap<MMIO(0x1000), R|W, iso>)              // unique device capability
      (1 c   : sess client)                              // linear session endpoint
      (i     : Int)
      : Int ! {Device, Chan}                             // effect row
    = let w = revise(dev, cap<MMIO(0x1000), W, iso>) in  // attenuated to write-only
      let sent = perform send(c, i) in
      perform give(w, sent)

  /// Effectful arrows: `=>` is the default effectful row.
  total fn twice (f : Int => Int) : Int => Int
    = fn (x : Int) => f (f x)

  total fn main : Int
    = let xs = array_set (array_set (array_set (array_new 3 0) 0 2) 1 5) 2 9 in
      (locate xs 5 7).1
```

---

## Core Design Axioms (A1–A15)

Every compiler pass, IR layer, and verification gate enforces 15 non-negotiable design axioms ([`docs/spec/specification.md`](docs/spec/specification.md) §0.5):

| # | Axiom | Guarantee |
|---|---|---|
| **A1** | **Agent-first explicitness** | Unambiguous, arbitrarily explicit syntax; all inferred facts writable; structured JSON diagnostics (`--json`) and `--explain` API. |
| **A2** | **Total by default** | Functions must be provably terminating unless `partial` / `div` is declared; termination metrics checked by the kernel. |
| **A3** | **No undefined behavior** | Overflow, out-of-bounds, division by zero, stale references, and uninitialized reads are statically excluded or trap deterministically (`hi_trap`, exit codes 64 and 70–81). |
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
  - The trusted kernel — all code reachable from `core.Check`, measured by a conservative `go/types` call graph (the conformance audit reports the measured size against the §8.1 `<10,000` ceiling) — re-checks types, proof terms, QTT linearity, effect rows, termination metrics, and erasure. It runs **no proof search and no SMT solver**: every arithmetic question it asks is settled by a certificate the module records, which elaboration and the pass driver produce.
- **Tactics & Inductive Data Proofs** *(drawing from Lean 4)*:
  - Kernel-replayed tactics: `induction`, `cases`, `simp` (with smart unfolding of total recursive definitions and congruence by substitution), `omega`, `linarith`, `rewrite`, `unfold`, `refl`, `exact`, `assumption`, `have`, `congr`, `intro`, the counterexample-guided `cegis`, and `smt` (an external solver's unsat core selects the hypotheses; the kernel replays the in-process certificate).
  - Used throughout `std/` to prove list fusion and sorting soundness (`sort_permutes`, `sort_sorted`), Patricia-trie persistent-map lookup laws, run-length codec round trips, LTL monitor soundness, sparse-tensor laws, quantization bounds, consensus quorum intersection, and transaction isolation laws.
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
  - Deterministic deallocation only: linear last-use release (`lifetime-place`, `linear-drop-insert`), whole-region arena mark-and-reset (`region-arena`, `region-reset-place`) backed by a single `mmap` reservation, a region's boxed result evacuated by type-directed copiers that preserve sharing, and in-place functional updates and constructor-cell reuse (`inplace-update`, `fp2-inplace`) proven from linearity and uniqueness rather than runtime refcounts: a linear parameter is unique only when every call passes it a fresh or uniquely held value (*Linearity and Uniqueness: An Entente Cordiale*), the kernel rejects an in-place update of anything else, and a linear but shared value is copied.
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
  - The standard library covers systems work in HILANG itself: `std::os` (files, directories, arguments, environment, clocks, sleep, exit, with typed `IoError`s), UTF-8 `std::string` (decoding, search, split/trim, exact `parseInt`/`showInt`, a linear builder), `std::char`, `std::hash` (deterministic wyhash), `std::hashmap` (linear probing with backward-shift deletion) and `std::vec`, both updated in place when owned linearly, and `std::persistent` (Patricia-trie maps, measured maps, radix-balanced persistent vectors). Every Io runtime routine is proved equal to its reference form per system, like user code.
- **First-Class Semiring Grades & Coeffects** *(drawing from Granule, ICFP 2026 unified graded types)*:
  - Built-in ordered semirings for computational cost (`c ≤ ...`), stack depth (`stack ≤ ...`), allocation (`allocation ≤ 0`), memory footprint, code size (`@[size(n)]`), worst-case execution time (`wcet-report`), energy, bandwidth, and agent reliability grades.
  - Grades are checked by the kernel, verified against the interpreter (`hitest --mode cost`), and emitted into the artifact manifest.

### 4. Security, Capabilities, and Protocols

- **Linear Session Types** *(drawing from linear-logic session calculi)*:
  - Linear channel endpoints (`sess`), protocol duality checking, progress verification, and channel buffer lowering (`session-lower`) trapping cleanly on full/empty violations (exit codes 72/73).
- **Unforgeable Capabilities & Revocable Typestate** *(drawing from CHERI, PLDI 2026 revocable capabilities)*:
  - No ambient authority for MMIO devices, interrupts, or RISC-V SBI (`cap<SBI>`, `cap<MMIO(0x1000), R|W, iso>`). Capabilities carry rights (`R|W|X`) and a deny-capability role (`iso trn ref val box tag`), cannot be forged, are checked against the rights each operation declares, can be attenuated (`revise`) and revoked (`revoke`, typestate), unique ones are threaded linearly, and all are completely erased at code generation (`core.EraseCapabilities`).
- **Information-Flow Control & Constant-Time Compilation**:
  - `Public ⊑ Secret` security lattice (`flow { x : Secret ⇒ result : Public }`, field-sensitive sinks `result.1`, `result.f`, or an effect operation), implicit-flow tracking, noninterference re-verified after optimization rounds (`flow-check-ir`), and `constant_time(x)` contract enforcement (`ct-branchless` if-conversion + `ct-restrict` forbidding secret-dependent branches, addresses, divisions, or non-CT calls).
- **Control-Flow Integrity**:
  - Backend-certified `cf-protect` with x86-64 CET `endbr64` landing pads (`+ibt`) and shadow-stack ELF property claims (`+shstk`).

### 5. Proof-Carrying Semantic Compiler and Backend

- **CORE Mid-End (Pre-Erasure)**:
  - Proof-driven bounds-check elimination (`bce`), checked-to-wrapping arithmetic rewriting, in-place updates of unique arrays (`inplace-update`), contract specialization (`contract-specialize`), guarded multi-versioning (`pre-minversion`), per-effect state fusion (`effect-fuse`), capability stripping (`cap-strip`), `@[law]` algebraic data rewrites (`proof-rewrite`), and `check-erasure`.
- **Polyhedral Loop Model** *(drawing from Polly, Polygeist, MLIR Linalg, LOOPer)*:
  - Because HILANG's refinement logic is Presburger arithmetic, affine loop bounds are already polyhedral specifications: `poly-lift`, `poly-schedule` (tile/fuse/interchange/skew with Omega-test legality proofs), and `poly-extract`.
- **Custom Semantic SSA Backend (`internal/backend`)**:
  - **Persistent, Versioned E-Graphs & Equality Saturation** *(drawing from egg, egglog, DialEgg, Tamagoyaki 2026, Versioned E-Graphs PLDI 2026, E-Path CFG saturation)*: shared base e-graphs with compaction hysteresis, CAS-persisted extraction plans, law-directed rewrites, and grade-guided cost extraction.
  - **BDD-Proven Superoptimization & SIMD Synthesis** *(drawing from Souper, STOKE, Minotaur OOPSLA 2024)*: enumerative straight-line and SIMD lane synthesis filtered on samples and proven bit-exact by BDDs (SSE2, AVX2 4-lane `ymm`, NEON, Wasm SIMD128).
  - **SSA Optimization Suite**: whole-module component-decomposed inlining, natural-loop LICM with preheader insertion, Memory SSA mod/ref & load elimination, interval range analysis with threshold widening, dominator SCCP, effect-aware GVN/PRE, induction-variable analysis, loop unrolling, self tail-call elimination, profile-guided optimization (`hilang.profile`), tensor kernel recognition, instruction scheduling, and effect-directed hot/cold block layout—all governed by cycle-guarded convergence and explicit `ResourceBudget` telemetry.
  - **Register Allocation**: call- and clobber-aware live-interval linear scan (O1–O3) and deterministic PBQP reductions with R1/R2/RN rules (O4), move coalescing, constant rematerialization, independent FP register allocation, and deletion-witness equation validation (`regalloc_check.go`).
  - **Translation Validation & Machine-Code Lifting** *(drawing from CompCert, CakeML, Alive2)*: value-graph bisimulation (`internal/vg`), digest-bound `ReflCert` claim checkers (`(beforeHash, afterHash)`), uncached verification (`ReflCert.VerifyUncached`), and `golang.org/x/arch` machine-code decoding + lifting back into value graphs (`mcvalidate.go`).
- **Exact-Machine Target Codegen (`internal/codegen`)**:
  - Pure-Go deterministic writers for **Linux static PIE ELF64** (zero `PT_INTERP`, zero `DT_NEEDED`, DWARF 5, `.eh_frame`, GNU CPU/CET properties, `.note.hilang.manifest`), **freestanding bare-metal ELF + raw `.bin`/Intel `.hex` firmware images** (generated `_start`, IDT/interrupt stubs, COM1 UART), **WebAssembly (`wasm32-wasi`, `wasm32-wasi-threads`, `wasm64-wasi`)**, **eBPF (`bpfel-unknown-none`)**, plus selectable textual **LLVM IR (`--backend=llvm`)** compiled via `llc`/`ld.lld`.
  - Exact CPU feature selection via `--target-cpu=native|<level>[,+feat|-feat]` (`popcnt`, `lzcnt`, `bmi1`, `bmi2`, `avx2`, `ibt`, `shstk`, plus AArch64 `lse`/`cssc` and RISC-V `zba`/`zbb`/`zicond` in the encoders).

### 6. Hermetic Content-Addressed Build System and Toolchain

- **Content-Addressed Query Engine & `hibuild`** *(drawing from rustc/Salsa, Build Systems à la Carte, Bazel REAPI v2, Buck2, Nix)*:
  - Pure memoized compiler queries and build actions keyed by BLAKE2b-256 of canonical CBOR (`inputs`, `outputs`, `tools`, `env`, `platform` including resolved CPU features, `flags`). No build identity; byte-identical across `GOMAXPROCS`, environment variables, and relocated paths.
  - Starlark `BUILD.hi` planner (`hi_library`, `hi_binary`, `hi_test`, `action`), relocatable zstd-compressed CAS, persistent `hic --worker` daemons, Linux namespace (`pivot_root`) + seccomp sandboxing, and `hibuild serve` REAPI v2 gRPC/HTTP remote cache & execution server (SHA-256 wire digests, output directories, working directories, input/output symlinks), interoperable with any REAPI server.
  - Packages: `hi.pkg` manifests with path, git-commit and SHA-256-pinned archive sources, minimal version selection, trees vendored into the CAS and pinned by `hi.lock`, and `load("@pkg//…")` of package Starlark.
- **Full Developer & Agent Toolchain (55 `cmd/hi*` Binaries)**:
  - Core tools: `hic` (compiler driver, `--emit=elf|obj|asm|llvm|check|qasm|r1cs|plonk|verilog|spirv|proverif|p4|...`), `hibuild`, `hils` (LSP with proof-state hover, inlay hints, ghost/proof semantic tokens), `hidap` (native Linux `ptrace` + DWARF 5 debugger with virtual `Proof`/`EffectRow`/`Grade`/`Region` scopes from the binary manifest, plus interpreter fallback), `hitest` (unit, golden, cross, differential, property+shrinking, coverage-guided fuzz, metamorphic, repro, kernel, reject, cost, A/B ablation, perf, conformance, and the foundational and domain-tool suites), `hifmt`, `hilint` (with `--fix`), `hidoc`, `hirepl`, `himanifest` (`verify --strict`, `show`), and `hiboot`.
  - Plus **44 specialized domain tools** (`hiagent`, `hiagentsec`, `hiams`, `hicert`, `hicgra`, `hicodec`, `hicomponent`, `hideploy`, `hidistributed`, `hidqc`, `hifair`, `hifed`, `hiftqc`, `higrad`, `hihls`, `hilineage`, `himath`, `himodel`, `himon`, `hinet`, `hineuro`, `hionline`, `hiparallel`, `hiparse`, `hipersistent`, `hipim`, `hiprob`, `hiproof`, `hiproto`, `hiprov`, `hiquant`, `hirate`, `hirepo`, `hirt`, `hisecure`, `hisem`, `hishader`, `hishift`, `hisync`, `hisynth`, `hitee`, `hitx`, `hiwasmfx`, `hizk`).
- **Supply Chain & Release Verification**:
  - `hibuild release` / `./scripts/release.sh` produces reproducible toolchain bundles, `std-manifest.json`, CycloneDX 1.5 SBOMs, and SLSA v1.1 provenance attestations verified by `hibuild verify-release`.

### 7. Specialized Domains and the 529-Pass Catalog (§§13–52)

Beyond the core frontend (20 passes), CORE mid-end (14 passes), and native backend (41 passes), HILANG specifies and registers **452 domain passes** across 40 specialized research domains (`docs/spec/implementation.md` §§13–52, implemented under `internal/domains/` and exercised by `hitest --domains`):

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

The generated [conformance audit](docs/reference/conformance-audit.md) records the pass inventory, tool and stdlib counts, trusted kernel size and measured checks. Regenerate it with `hitest --suite . --mode conformance --update`. The checked-in report leaves requirements that depend on local solvers, emulators or benchmark records partial. The command reports their live verdicts, including benchmark evidence from `dist/evidence/` only when its input hash matches. A failing probe or test fails the gate and appears in both reports.

### What the audit checks

| Area | How it is verified |
|---|---|
| **Compiler Host** | Pure Go (`CGO_ENABLED=0`, Go 1.27), static reproducible builds, zero cgo dependencies (`go.mod`). |
| **Trusted Kernel (§8.1)** | Lines of the code reachable from `core.Check` (a conservative `go/types` call graph) against the 10,000-line ceiling, and that no solver or process execution is reachable; the `testdata/kernel` accept/reject corpus (termination, QTT linearity and capabilities, erasure, universes, positivity, effect-row escape, tactics). |
| **Reject Fixtures** | Every `testdata/reject` and `testdata/kernel/reject` fixture, and every `testdata` source rejected on purpose, declares its expected diagnostic (`// expect-error: CODE kernel-code=… line=… message="…"`); `hitest --mode reject` fails any fixture accepted or rejected for another reason. |
| **Execution Matrix** | `x86_64-unknown-linux-gnu`, `x86_64-unknown-none-elf` (in-process emulator), `wasm32-wasi`/`wasm64-wasi` (Node WASI), `wasm32-wasi-threads` (Node WASI with a worker_threads `thread-spawn` shim), `bpfel-unknown-none` (RFC 9669 verifier + VM), `--backend=llvm`. A program is skipped on a target only for a capability that target declares it lacks (`verify.TargetLimits`, reported by the backend as a typed `LimitError`); every other difference is a failure. |
| **Strict Manifest Verification** | `--strict` builds verify their embedded manifests strictly on every active target, including the no-GC/RC and static-linking checks, and fail unless every function's machine code is lifted and proved equal to its MIR (the manifest's `machine_validation`; under `--backend=llvm` llc's x86-64, AArch64 and RISC-V code is lifted and checked against the MIR before register allocation). |
| **Reproducibility** | Byte-identical rebuilds across `GOMAXPROCS`, `TZ`/`LANG`, and relocated paths on every active target; `hiboot --verify` rebuilds `hic` twice and requires both rebuilds and the running toolchain to emit identical outputs for the bootstrap programs and stage `hi1`. |
| **Performance** | `TestComparativePerformanceGates` and `TestPassABAblationAndGates` (HILANG vs C/Rust/LLVM, per-pass A/B ablation using the median ratio of 11 alternating-order pairs); no speedup figure is quoted. |

### Explicit Scope Exclusions & Planned Work

The trusted kernel currently exceeds the §8.1 size limit. The audit counts reachable code across packages, not a selected list of kernel files.

1. **Self-hosting compiler** (§10 Phase 14): partial. The front end is written in HILANG: stage `hi1` (`testdata/bootstrap/hi1`) normalizes, lexes and parses a source and writes `internal/syntax`'s encoded syntax tree or syntax errors byte for byte, checked on every source of the tree, on error inputs and on truncated sources; `hiboot --verify` builds it with both rebuilt `hic` binaries and runs that differential. The elaborator, kernel and backend are still Go. `testdata/bootstrap/eval0.hi` is a HILANG constant evaluator checked against the Go constant folder.
2. **ARM64 (`aarch64`) and RISC-V (`riscv64`) execution** (§5, §10 Phases 10–11): both build strictly, hosted and freestanding, and the audit's strict probe builds `testdata/fact.hi` for both with every function's machine code proved equal to its MIR. Execution needs qemu: where it is installed, the audit runs `testdata/operators.hi` under qemu-user against the host's outcome, `TestCrossTargetsRunUnderQemu` runs the execution cases on each architecture's baseline CPU and on one with every extension the backend uses, and the interrupt tests boot freestanding images under qemu-system. Without qemu the audit records SEC-5-ARM-RV `partial`, naming the runs it could not make.
3. **LLVM validation**: `--backend=llvm` supports x86-64, AArch64 and RISC-V Linux. The lifters do not cover every instruction sequence or loop transformation llc emits. `--strict` rejects any build with an unproved function. Wasm, eBPF and freestanding targets use the custom backend only.
4. **External SMT solvers (`z3`, `cvc5`)**: used over SMT-LIB2 when installed (`--solver=both` is the default; `--strict` fails when a requested solver is absent); without them the audit reports A7 as `partial` (kernel replay verified, dual-solver cross-check not run).

---

## Quick Start

### Prerequisites

- **Required:** Go `1.27+` (Linux x86-64 for native execution, `ptrace` DAP, and Linux sandbox tests)
- **Optional (for full CI gates):** `node` (Wasm32/Wasm64 WASI execution), `qemu-aarch64` and `qemu-riscv64` (cross-target execution), `z3` and `cvc5` (dual external SMT verification), `clang`, `gcc`, `rustc`, `llc`, `ld.lld` (comparative benchmarks & LLVM backend), `iverilog`, `spirv-tools`, `openqasm3` (domain artifact checks)

### Build, Compile, and Verify

```bash
# Build all 55 reproducible static CLI binaries into dist/bin/
make build

# Compile a HILANG program to a static PIE x86-64 Linux ELF (no libc, no GC);
# --solver=kernel uses the in-process prover alone (drop it once z3 and cvc5 are installed)
./dist/bin/hic --strict --solver=kernel --emit elf --target x86_64-unknown-linux-gnu -o /tmp/fact testdata/fact.hi

# Independently verify the binary's embedded proof manifest, pass chain, and no-GC/RC contract
./dist/bin/himanifest verify --strict /tmp/fact

# Run the full Go test suite and check generated pass-inventory freshness
make vet generate-check test

# Run additional verification gates
make verify-manifests   # Strict manifest verification across ELF, freestanding, Wasm32/64, eBPF, LLVM
make test-cross         # Cross-target differential execution
make test-domains       # Foundational and domain-tool semantic suites
make test-ab            # 12-pass backend A/B ablation gate (recorded in dist/evidence for the audit)
make test-perf          # Comparative HILANG vs C/Rust/LLVM benchmarks (recorded in dist/evidence for the audit)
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
│   ├── core/                    # CORE AST, trusted kernel, elaboration, QTT, effects, mid-end
│   ├── presburger/              # In-process Fourier–Motzkin + Farkas + Omega-test prover
│   ├── bv/                      # In-process BDD bit-vector equivalence solver
│   ├── solver/                  # Out-of-process Z3 / cvc5 SMT-LIB2 bridge
│   ├── cert/ & vg/              # Digest-bound ReflCert chains & value-graph translation validator
│   ├── passes/                  # 529-pass inventory, registry, and generator (passes.json)
│   ├── domains/                 # 89 domain packages covering §§13–52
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
├── std/                         # 89 embedded HILANG standard library modules (*.hi)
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
  - **[Design Manifesto & 529-Pass Catalog](docs/spec/implementation.md)** — Full research foundation (47 foundational sources + 2026 addendum) and authoritative pass definitions across §§4.3–4.4 and §§13–52.
  - **[Implementation Choices (C1–C23)](docs/spec/choices.md)** — Normative record of integer semantics, trap exit codes, syntax reconciliation, solver trust, effect lowering, CBOR/BLAKE2b encodings, register files, entry ABI, arrays, Schubfach float formatting, interrupts/SBI, higher-rank polymorphism, eBPF programs, MMIO, C foreign functions, the closure ABI, and proper tail calls.
- **Architecture (`docs/architecture/`):**
  - **[Native Semantic Backend](docs/architecture/backend.md)** — Deep technical documentation of `internal/backend`, CPU feature selection, SSA IR, e-graph/superoptimizer pipeline, register allocation, machine-code validation, linking, and DWARF.
- **Generated References (`docs/reference/`):**
  - **[Pass Classification](docs/reference/pass-classification.md)** — Machine-generated classification of all 529 passes (`go generate ./internal/passes`).
  - **[Conformance Audit](docs/reference/conformance-audit.md)** — Live-verified conformance matrix (`hitest --mode conformance`).
