# HILANG — Implementation Document

**Status:** normative design and build plan for a from-scratch language, compiler, toolchain, and build system.
**Host implementation language:** Rust 2024 edition (23-crate Cargo workspace, `resolver = "3"`).
**Primary targets:** Linux ELF on `x86_64`, `aarch64`, `riscv64`; freestanding/bare-metal ELF on the same three ISAs.
**Compatibility policy:** none. No legacy syntax, no ABI compatibility shims, no deprecated paths, no optional compat modes. Every design decision may break anything that came before it.

---

## 0. What this document is

HILANG is a language designed for **AI coding agents** to author. That single constraint drives the entire design: agents can emit unbounded amounts of explicit syntax, can maintain proof obligations, and benefit from machine-checkable contracts more than humans do. Where a human-oriented language would hide information behind inference, ergonomic shorthand, or runtime checks, HILANG makes it explicit, checkable, and available to the optimizer.

The design goal is not "a nicer C". It is:

> Every semantic property the author states — preconditions, postconditions, invariants, effects, multiplicities, costs, protocol states, laws, representation hints — survives from source text into the backend, is independently checked, and is consumed by optimization passes. The emitted binary should resemble the best hand-tuned assembly a human could write, but the tuning is *derived and verified* rather than promised.

**No automatic memory management.** Emitted HILANG programs contain **no garbage collector and no reference counting**. Every allocation has a statically known, deterministic deallocation point derived from linear ownership or an explicit region reset. This applies to all targets, including Wasm and bare metal; neither the Rust 2024 host compiler nor any output binary contains a tracing GC or reference-counting runtime.

This document specifies:

1. the language and its type/effect/refinement/grade theory (§3),
2. the compiler pipeline, IR stack, and complete pass inventory (§4),
3. code generation, ELF emission, and freestanding support (§5),
4. the full toolchain: driver, build system, LSP, DAP, test and verification tooling (§6),
5. the Rust 2024 implementation plan and the researched crate choices (§7),
6. testing, verification, and quality gates (§8),
7. phased delivery and risks (§9–§10),
8. normative appendices: the maximal function signature, effect grammar, grade algebra, build files, CLI transcripts (§A–§F).

Everything here is greenfield. Where a capability is hard, the text states the mechanism, the trust boundary, and the mitigation. In §§13–52, an *Adoption* paragraph states what HILANG takes from the cited research; what the compiler does is the section's pass table, each pass implemented as `docs/reference/pass-classification.md` records, and its *On HILANG* paragraph where it has one. What is not done is listed in the README's scope exclusions.

---

## 1. Design axioms

These are non-negotiable and every later section follows from them.

| # | Axiom | Consequence |
|---|---|---|
| A1 | **Agent-first explicitness** | Syntax is allowed to be arbitrarily verbose. All inferred facts can also be written down. Diagnostics are structured, not prose-only. |
| A2 | **Total by default** | Nontermination is an effect (`div`) that must be declared. Bounds on recursion are part of the signature. |
| A3 | **No undefined behavior** | Overflow, out-of-bounds, null, data races, uninitialized reads, and aliasing violations are either statically excluded or dynamically trapped with defined semantics. |
| A4 | **Proof irrelevance and erasure** | Proofs have no runtime representation. They are still typechecked and are passed as optimizer facts. |
| A5 | **Quantitative type theory** | Every binder has multiplicity `0` (erased), `1` (linear), or `ω` (unrestricted). Ownership is a type fact. |
| A6 | **Algebraic effects with rows** | Effects are declared, row-polymorphic, and handled by user code. The absence of an effect is also information. |
| A7 | **Refinements plus kernel proofs** | SMT solves obligations; a small kernel re-checks certificates. Two independent solvers reduce single-solver trust. |
| A8 | **Grades are first-class** | Cost, allocation, stack depth, secret-flow, and timing are semiring-graded and available to the pass manager. |
| A9 | **Contracts reach the backend** | No pass may drop annotations silently; every rewrite must preserve or transform them explicitly. |
| A10 | **Effects are the mod/ref summary** | A call's declared row is the exact set of observable things it may do; there is no "opaque call clobbers everything". |
| A11 | **Hermetic, content-addressed everything** | Sources, toolchain, flags, environment, proofs, and outputs are hashed. Builds have no "build identity" (see §6.2). |
| A12 | **Verifiable artifacts** | Every output carries a machine-checkable manifest: source hashes, proof certificates, pass log, target triple, WCET/grade report, SBOM. |
| A13 | **No GC, no RC** | Emitted programs have no collector, no refcounts, no write barriers, no finalizers, and no safepoints. Reclamation is linear drop or explicit region reset at a proved point. |
| A14 | **One exact machine, no runtime cost for anything knowable** | A build targets exactly one machine: the triple plus the CPU's instruction-set extensions (`--target-cpu`, default `native`). Everything decidable at compile time is decided there. Artifacts contain no CPU-feature detection, no multi-versioned code, no IFUNC resolvers, no dynamic linking, no JIT, and no fallback paths for other machines. Portability is a non-goal. |
| A15 | **The binary over the compiler** | The compiler does as much as it can for the most optimal binary. No optimization or feature is skipped, gated off by default or cut short because of compile time or a small expected gain: `--opt` defaults to 4, saturation and analyses run to their fixpoints, bounded only by memory and termination. |

A14 is the performance axiom every other section is read against. Work moves from run time to compile time whenever its inputs are known at compile time: target features, constants, closed effect handlers, loop trip counts, data representations, handler evidence and profiles. Run-time work remains only for values that genuinely vary between runs of the same artifact on the same machine: program input, process limits imposed by the environment, and thread interleavings. An artifact records its machine (the resolved feature list in the manifest; on x86-64 also the `GNU_PROPERTY_X86_ISA_1_NEEDED` ELF property). Running it on a machine without those features is outside its contract: no instruction is spent on checking. Code that exists only so that an artifact runs on more machines is dead weight and is removed.

A11/A12 follow directly from the "postmodern build system" analysis in [jade.fyi's 2025 update](https://jade.fyi/blog/the-postmodern-build-system): trustworthy incrementalism requires treating build actions as pure functions keyed by hashes, not by a notion of "the previous build". Our compiler's query cache (§4.1) and the build tool's action cache (§6.2) share the same hash language.

---

## 2. Research foundation

### 2.1 Adopted results

| Research area | Source | What HILANG takes |
|---|---|---|
| Dependent types, equation compiler, tactics, termination | [Lean 4 — Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/Dependent-Type-Theory), [Induction and Recursion](https://lean-lang.org/theorem_proving_in_lean4/induction-and-recursion) | Kernel-checked core, equation compilation outside the trusted base, tactic scripts, `termination_by`/`decreasing_by` |
| Quantitative type theory | [Idris 2: Quantitative Type Theory in Practice (ECOOP 2021)](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECOOP.2021.9) | `0`/`1`/`ω` multiplicities, erased proofs, linear resources in a dependent language |
| Algebraic effects and handlers | [Koka language](https://koka-lang.github.io/koka/doc/book.html), [Algebraic effects for functional programming (Leijen)](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/08/algeff-tr-2016-v3.pdf), [Koka publications (evidence passing)](https://www.microsoft.com/en-us/research/project/koka/publications) | Row-polymorphic effects, handler answer types, evidence translation, handler fusion |
| Refinement types / SMT | [Liquid Haskell specification reference](https://ucsd-progsys.github.io/liquidhaskell/specifications), [Liquid Haskell tutorial](https://liquid.kosmikus.org/01-intro.html) | `{v : T \| φ}` refinements, ghost measures, invariant checking, proof budgets |
| Dependent effect systems | [A Category-Theoretic Framework for Dependent Effect Systems (2026)](https://arxiv.org/html/2601.14846v1), [Answer Refinement Modification for Algebraic Effects (PACMPL)](https://dl.acm.org/doi/full/10.1145/3633280) | Refinements indexed by effect rows; handler postconditions that refine the answer type |
| Graded/coeffect types | [Granule project](https://granule-project.github.io/granule.html), [Quantitative program reasoning with graded modal types](https://dl.acm.org/doi/10.1145/3341714), [Graded types and Algebraic Effects (2024 slides)](https://dorchard.github.io/slides/granule-srepls-2024.pdf) | Semiring-graded arrows, coeffect annotations, cost/WCET as types |
| Linear types inside dependent theory | [Linear Types inside Dependent Type Theory (TYPES 2025)](https://msp.cis.strath.ac.uk/types2025/abstracts/TYPES2025_paper91.pdf), [Dependent Multiplicities in Dependent Linear Type Theory (2025/2026)](https://arxiv.org/abs/2507.08759) | Combining QTT with dependent indices; borrow/region proofs |
| Parallel/answer-type effects | [Parallel Algebraic Effect Handlers (PACMPL)](https://dl.acm.org/doi/10.1145/3674651), [Modal Effect Types (PACMPL)](https://dl.acm.org/doi/10.1145/3720476) | Structured concurrency in the effect row; modal isolation of effects |
| Session/behavioral types | [Comparing session type systems derived from linear logic (2024/2025)](https://arxiv.org/html/2401.14763v2), [Session type implementations](https://groups.inf.ed.ac.uk/abcd/session-implementations.html), [Fusing session-typed concurrency into functional programming (2025)](https://pure.mpg.de/rest/items/item_3709373_2/component/file_3709374/content) | Linear channels, protocol states, duality checking, no orphan messages |
| Capability machines | [CHERI: A RISC capability machine for practical memory safety](https://www.cl.cam.ac.uk/techreports/UCAM-CL-TR-858.pdf), [CHERI memory safety analysis](https://www.cl.cam.ac.uk/techreports/UCAM-CL-TR-975.pdf) | Type-level capabilities for device/MMIO access; no ambient authority |
| Verified compilation / translation validation | [CompCert (CACM)](https://dl.acm.org/doi/fullHtml/10.1145/1538788.1538814), [CakeML (POPL 2015)](https://dl.acm.org/doi/10.1145/2535838.2535841), [Verified CakeML backend](https://trustworthy.systems/publications/full_text/Tan_MKFON_19.pdf), [Alive2: bounded translation validation for LLVM](https://dl.acm.org/doi/10.1145/3453483.3454030) | Each optimization pass emits a checkable certificate; LLVM-level passes get bounded SMT validation |
| Equality saturation / e-graphs | [egg: Fast and extensible equality saturation (POPL 2021)](https://dl.acm.org/doi/10.1145/3434304), [egglog: unifying Datalog and equality saturation (PLDI 2023)](https://ztatlock.net/pubs/2023-pldi-egglog/2023-pldi-egglog.pdf), [Guided Equality Saturation (2024)](https://dl.acm.org/doi/10.1145/3632900) | Law-directed optimizer, cost-model extraction, no phase-ordering cliff |
| Superoptimization / synthesis | [Souper (LLVM IR superoptimizer)](https://github.com/google/souper), [A Synthesizing Superoptimizer](https://arxiv.org/html/1711.04422), [STOKE](https://github.com/StanfordPL/stoke), [Stochastic superoptimization (ASPLOS 2013)](https://dl.acm.org/doi/10.1145/2451116.2451150), [Minotaur SIMD superoptimizer (OOPSLA 2024)](https://dl.acm.org/doi/10.1145/3689766) | Hot-basic-block rewriting with SMT equivalence and cost grading; SIMD-specific synthesis |
| Demand-driven/incremental compilers | [rustc query system](https://rustc-dev-guide.rust-lang.org/query.html), [rustc incremental compilation](https://rustc-dev-guide.rust-lang.org/queries/incremental-compilation.html), [Salsa](https://github.com/salsa-rs/salsa) | Compiler organized as pure memoized queries keyed by content hashes |
| Build systems | [Build systems à la carte](https://www.microsoft.com/en-us/research/uploads/prod/2018/03/build-systems.pdf), [Bazel remote caching](https://bazel.build/docs/remote-caching), [Bazel Remote APIs](https://github.com/bazelbuild/remote-apis), [Nix vs Bazel/Buck comparison](https://zemdregon.github.io/nix-docs/comparisons/nix-vs-bazel-buck), [Bazel persistent workers](https://bazel.build/remote/persistent) | Applicative plan + dynamic subplans, CAS/action-cache split, REAPI-compatible workers, hermetic sandboxes |
| Compiler IR infrastructure | [MLIR rationale](https://mlir.llvm.org/docs/Rationale/Rationale), [MLIR language reference](https://mlir.llvm.org/docs/LangRef), [Cranelift](https://cranelift.dev/), [LLD](https://lld.llvm.org/), [Clang cross-compilation target triples](https://clang.llvm.org/docs/CrossCompilation.html) | Multi-level IR, optional second backend, LLVM/lld for ELF and bare metal |

### 2.2 The key synthesis

None of these ideas is novel in isolation. The research contribution of HILANG is the **pipeline**: a single typed IR where

- proof terms (Lean/Idris style) and SMT refinements (Liquid style) describe the *same* predicates,
- effect rows (Koka style) provide exact mod/ref summaries to the optimizer,
- multiplicities (QTT) provide alias/lifetime facts without conservative analysis,
- grades (Granule style) provide an algebraic objective function for the pass manager, and
- everything is hashed into the build key so that a change to a proof, a law, or a solver version invalidates exactly the right artifacts.

C obtains similar code quality only through undefined behavior and programmer promises. HILANG obtains it through checked facts. That is the whole point.

---

## 3. Language specification

### 3.1 Lexical structure and files

- Source files are UTF-8, extension `.hi`.
- A unit of compilation is a **module**. Modules are identified by a content address plus a human-readable name. There is no search path; imports name hashes or lockfile aliases.
- Layout is optional: braces and semicolons are always accepted; indentation is sugar resolved before elaboration.
- Comments: `//` line, `/* … */` block, `///` documentation, `//!` proof-note (emitted into proof certificates).
- Attributes: `@[name, name(arg, ...)]` attach metadata to the following declaration. The compiler's attribute registry (`crates/hi-core/src/attributes.rs`) lists every attribute with its arguments and the declarations it applies to; an unknown attribute, one where it does not apply, or a malformed argument is an elaboration error.

Unicode in identifiers is allowed but normalized to NFC. Agents are expected to use descriptive ASCII names; the compiler does not care.

### 3.2 Core type theory

```
Term   ::=  x | λ q x:T. t | Π q x:T. T | Σ q x:T. T
        |  {v:T | φ} | Type u | Prop | SProp
        |  effect { l₁:T₁, … | ρ } | grade g | cap R | sess S
        |  t t | let q x = t in t | match t with { … }
        |  by { tactic* } | rewrite t using p | t ▹ T
q      ::=  0 | 1 | ω                      -- QTT multiplicity
u      ::=  0 | 1 | …                      -- cumulative universes
```

Key rules:

1. ** universes**: `Type u : Type (u+1)`; `Prop` is impredicative and proof-irrelevant; `SProp` is strictly proof-irrelevant (no elimination into `Type` except through singleton elimination). Proofs live in `Prop`/`SProp`.
2. **multiplicities**: `0` binders are erased and may be used arbitrarily many times in types/proofs but never at runtime; `1` binders may be used at most once along every path — a linear data or array value unused on a path is dropped there (`linear-drop-insert`), while capabilities, session endpoints and region tokens must be consumed exactly once; `ω` binders may be duplicated/dropped. Multiplicity arithmetic is the standard semiring `{0,1,ω}` with `1+1=ω`; an argument's usage is scaled by the callee parameter's multiplicity, a closure capturing a linear value is linear, and a pattern variable gets the scrutinee's multiplicity times its field's. `borrow x in e` gives `e` a read-only `View<T>` of `x` that may not escape through `e`'s type.
3. **refinements**: `{v : T | φ}` where `φ` is a formula in the logic (Presburger + bitvectors + arrays + algebraic datatypes + user measures). Refinements are encoded as `Σ (v:T). Proof φ` in Core, but the refinement checker discharges them with SMT and emits a compact certificate rather than building huge proof terms.
4. **effects**: a computation type is `A ! ε [g]`, where `ε` is an open effect row and `g` is a grade. The arrow is `(q x:A) -{ε}[g]-> B ! ε'`. Arrow types are compared by their domains, codomains, multiplicities and rows; grades are bounds the grade constraints check, not part of an arrow type's identity.
5. **grades**: an ordered semiring `(G, ≤, +, ·, 0, 1)`; grades compose sequentially with `·` and branch/join with `+`. Each effect gets a default grade; user grades refine it.
6. **sessions**: `S ::= !T.S | ?T.S | ⊕{l:S,…} | &{l:S,…} | end | μX.S`. Channels are `1`-multiplicity capabilities; duality and progress are checked on every send/receive. A session operation takes the endpoint as its first argument, ahead of the operation's declared parameters.
7. **capabilities**: `cap<Resource, R|W|X, role>` tokens for device registers, MMIO ranges, and privileged instructions. No ambient authority: a bare-metal driver must *receive* the capability.
8. **laws**: `@[law]` declarations state equations that the optimizer may use; laws are themselves theorems and must be checked. A law over `Int` parameters is an algebraic identity the backend's e-graph applies to machine arithmetic; any other law (over lists, functions, data) is a rewrite of CORE terms: the elaborator keeps its two sides as CORE terms, the kernel checks that they are the sides of the proved equation, that the left side is a call and binds every variable of the right, and that every function they call is total and pure, and the mid-end's `proof-rewrite` replaces calls matching the left side by the right (`std::list::map_fusion` turns `map f (map g xs)` into `map (compose f g) xs`, a chain of maps into one traversal). A law polymorphic in its type parameters holds at every type: a type argument of its sides is one of them (matched like any parameter, the types of the right side instantiated with it) or a closed type.
9. **definitional equality**: normalization by evaluation — terms evaluate to values (closures, neutral terms with elimination spines), with β, ζ, ι (match, `if`, recursors and projections on constructors), δ for total pure definitions (Lean 4's smart unfolding: a definition stays folded when its body gets stuck on a neutral argument), η for functions and for structures, and proof irrelevance; values are read back to a canonical text and compared. Universes are cumulative.
10. **inductive families**: `data D (params) (: Type u)? where …` — parameters stay fixed in every constructor's result, indices vary; constructors abstract parameters and mentioned index variables as erased implicits; strict positivity and the universe of every field are checked; `D.rec` is generated. Families occurring in each other's fields form a mutually inductive block: shared parameters, positivity across the block, one joint recursor (a motive per member). Nested occurrences (an `Array`'s element, or a parameter of another family whose constructors use it strictly positively) are auxiliary members with their own motives and recursors `D.rec_j`; structural termination reaches through them, an array element at an index proved in bounds being a strict subterm. Dependent matching unifies the constructor's indices with the scrutinee's and excludes impossible constructors.
11. **structures and classes**: a structure is a one-constructor family with generated projections `S.f` (the kernel admits them only in the generated form, which structure η relies on); records `{ f := e, … }` and `e.f` / `e.i` elaborate to the constructor and the projections. A class is a structure of superclass instances and methods; instances are named declarations (`name.m` per method, `name` the record of them) in a deterministic, coherent table — overlapping instance heads are rejected where declared — and instance arguments are found by depth-bounded search over the instances in scope and the table (`choices.md` C9).
12. **erasure and specialization**: after the kernel admits a module, monomorphization removes every multiplicity-0 argument and binder and copies each polymorphic function and family per tuple of concrete type and instance arguments (`max%Int%instOrdInt`, `List%Int`); a method projection of a known instance becomes a direct call of the instance's method, so resolved classes cost nothing at run time. Structure values use the data representation passes: a single-field structure is its field, others a block of fields (registers once the backend passes multi-word values). Pairs (Σ) and binary sums are data of the same kind — a pair is a block of its two components, an injection a block of its tag and payload — and a pair whose first binder has multiplicity 0 is its second component: the erased witness, its projection and its pattern variable disappear.

### 3.3 Declaration forms

```
module M where
  import h:<hash> as I

  effect State(S) { get : () -> S; put : S -> () }
  effect Exn(E)   { throw : E -> a }
  effect Io       { read : FD -> Bytes; write : FD -> Bytes -> () }
  effect Alloc(R) { alloc : Nat -> Ptr R; free : Ptr R -> () }
  effect Atom(L)  { cas : Ptr L -> Word -> Word -> Bool }
  effect Div      { loop : () -> a }

  handler stateH (s0 : 1 S) : State(S) ... -- answer type may be refined

  data Vect (n : Nat) (a : Type) where
    Nil : Vect 0 a
    Cons : (x:a) -> 1 Vect n a -> Vect (n+1) a

  structure Point (a : Type) where
    x : a
    y : a

  class Ord (a : Type) extends Eq a where
    le : a -> a -> Bool
    lt : a -> a -> Bool
    lt x y = le x y ∧ ¬ eq x y            -- default method

  instance ordInt : Ord Int where
    le x y = x ≤ y

  total fn larger [Ord a] (x : a) (y : a) : a       -- a class constraint: specialized per instance
    = if le x y then y else x

  mutual
    total fn even (n : Nat) : Bool = if n = 0 then true else odd (n - 1)
    total fn odd (n : Nat) : Bool = if n = 0 then false else even (n - 1)
  end

  measure Sorted : 1 Vect n Int -> Prop

  @[law] theorem map_fusion (f : b -> c) (g : a -> b) (xs : List a)
    : map f (map g xs) = map (compose f g) xs := by { induction xs }

  theorem search_sound ... := by { ... }

  macro square (x : Int) = x * x                   -- hygienic; Expr parameters are syntax

  protocol ClientServer where ...
```

`effect` declarations generate both operation constructors and handler interfaces. Effect rows are open by default; a closed row is written `{... | ∅}`.

### 3.4 The maximal function definition

This is the normative example of the annotation surface: every kind of semantic information a signature can carry, in the language the compiler checks. It is the fixture [`testdata/maximal_signature.hi`](../../testdata/maximal_signature.hi), which the test suite parses, formats, kernel-checks, compiles and runs. Most functions use a subset; nothing shown here is ignored by the compiler.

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

Notes on the non-obvious parts:

- `[Ordered a]` is an anonymous instance binder: `search` is specialized per instance (`search%Int%instOrderedInt`) and `le` becomes a direct call, so no dictionary exists at run time. Each binder of the telescope may start its own line (§1.1 layout).
- `hi`'s refinement mentions `lo` and `len(xs)`: the prover discharges the bounds of `array_get xs mid` from it, so the access carries no check.
- `allocation ≤ 0` is an **absence** annotation: if it were absent from the row we could not prove a no-allocation hot path to the caller. It is checked by measuring the body over the call graph (specification §2.3, RESOURCE-CONTRACT), and it lets `no-alloc-verify` prove the backend code allocation-free.
- `stack ≤ g` counts activation frames; its bound, like the allocation bound, is linear in the Int and Nat parameters — subtraction included, the bound then proved non-negative under the function's hypotheses — and may use `⌈t⌉` of a term and `⌈log₂ …⌉`, which the prover knows by its facts (non-negative, 0 up to 1 and at least 1 above, monotone, one smaller at half the argument). A recursive call costs the function's own declared bound at the call's arguments, so the halving search's `1 + ⌈log₂(hi - lo + 1)⌉` is proved by induction on the measure, and the measure `hi - lo` decreases through the quotient `(hi - lo) / 2`: a pure `let` (here `mid`) is its value to the termination, resource and refinement checks.
- `decreases` and `termination_by` are one contract in two spellings; `decreasing_by omega` is the tactic script the kernel runs on each decrease goal and keeps as the function's termination proof. Contracts on one line are separated by commas.
- `flow { secret : Secret ⇒ result.1 : Public }` is a checked noninterference contract on a component of the tuple result (`Int ** Bool`); `constant_time(secret)` switches instruction selection, branch layout, and the e-graph rewrite set to a constant-time subset (§4.4), and a branch on `secret` is a compile error.
- `cap<MMIO(0x1000), R|W, iso>` is a unique capability for one device window; `revise` may only attenuate it, and `sess client` is the linear endpoint of the protocol's `client` role. Both are threaded by linearity; a capability has no runtime value, and code generation erases it with the arguments that pass it (`core.EraseCapabilities`).
- `=>` is the effectful arrow: its latent row is the default effectful row (specification §1.5).
- `@[law]` theorems are kernel-proved equations the e-graph optimizer rewrites with.
- `proof_budget` and `solver` are *compilation* directives: they are part of the module hash, so changing them changes cache keys. `solver` chooses the external solvers that cross-check the obligations of the function's body, in place of `--solver`.

### 3.5 Effect semantics

Effect operations are algebraic operations with an answer type. A handler may:

* resume zero, one, or multiple times (multi-shot handlers require `ω` continuations),
* refine the answer type based on the operation argument (answer refinement modification, per [PACMPL 2023](https://dl.acm.org/doi/full/10.1145/3633280)),
* run in parallel with other handlers ([Parallel Algebraic Effect Handlers](https://dl.acm.org/doi/10.1145/3674651)),
* introduce a modal boundary isolating its effects ([Modal Effect Types](https://dl.acm.org/doi/10.1145/3720476)).

The compiler lowers effects in two stages:

1. **Evidence translation** (generalized evidence passing, Xie and Leijen, ICFP 2021) as a CORE→CORE translation over the whole defunctionalized program (`core.LowerEffects`): the evidence of a function is the handler of each operation it performs.
2. **Evidence elimination**: the handler is known at every call, so each function is specialized per evidence (and per the closures its parameters may hold) and every perform resolves to its clause at compile time; no dictionary exists at run time. A tail-resumptive clause runs in place (its body replaces the perform); a parameterised handler's state (`handler st (s : S)`, `resume k v with s'`) is one cell per activation, so `get`/`put` are a load and a store. Other clauses (non-tail resume, multishot, abort) are reached by yield bubbling through a yield cell, with defunctionalized continuations composed at bind points; only functions whose evidence holds such a clause test it. A perform under a handler in the same function calls the clause directly, and an abortive clause skips the rest of the handled computation. The built-in `throw` with no handler becomes a jump to a cold exit block with no unwind table. For `io`, the call becomes a direct syscall wrapper.

Rows support subeffecting (`{io} ≤ {io, exn<E>}`), masking, and polymorphic tails `ρ`. Grade inference propagates through rows: a function with row `{state<S>, exn<E> | ρ}` and grade `g` has an inferred grade `g + g_ρ`.

### 3.6 Refinement logic and proof trust

The logic supports:

- linear integer/natural arithmetic (Presburger), bitvectors, arrays, uninterpreted functions,
- algebraic datatypes with injectivity/disjointness,
- user **measures** (total structural functions),
- quantifiers over integer ranges whose ends are any terms (`∀ i < n, …`, `∃ i : Fin n, …`, `∀ x : Nat, …`, `∀ x, …`; choices.md C8), eliminated in proofs by witness and instantiation steps the kernel replays; membership (`∈`) and other domains are rejected at the quantifier,
- session-state and capability predicates,
- grade inequalities over the semiring.

Obligations are generated at:

- refinement subtyping,
- precondition discharge at call sites,
- postcondition verification at returns,
- termination decrease,
- effect-row inclusion and grade bounds,
- law proofs,
- representation-hint validity (sentinel uniqueness, packing bounds),
- constant-time noninterference checks.

Trust model:

1. Z3 and cvc5 are invoked out-of-process over SMT-LIB2 (`crates/hi-solver/src/process.rs`) on every obligation when installed. Agreement produces a compact certificate; disagreement is a compiler error with both models.
2. A strictly isolated Rust kernel (`crates/hi-kernel`) re-checks certificates for the fragment we emit (equality, linear arithmetic, datatype reasoning). For obligations outside that fragment, the certificate records both solver answers and the exact SMT-LIB2 input; these are shipped in the artifact manifest.
3. `--solver both` is the default for release builds. `--solver none` is allowed only for exploratory REPL use and never for emitted binaries.

### 3.7 Termination, coverage, determinism

- Total functions are mandatory unless `effect div` is declared.
- Termination metrics are expressions; `decreasing_by` attaches a tactic proof. Mutually recursive functions — a strongly connected component of the saturated-call graph — are checked together: a measure per member (declared, or found by search among structural and Int/Nat parameters), all structural or all linear (lexicographic tuples allowed), and every call between members must decrease the callee's measure at its arguments below the caller's; structural descent follows subterms across a mutually inductive block, and method calls of known instances count as calls of the instance's methods.
- Pattern matching is compiled to decision trees with exhaustiveness/inaccessibility checking (Lean-style equation compiler principle: compilation is untrusted, output is checked).
- Determinism: a function whose row contains no `io`, `atom`, `time`, or nondeterminism effect is pure; the optimizer may duplicate/reorder its computation freely. With `atom<L>` present, linearizability specs attached to the effect govern reordering.

### 3.8 Information flow, timing, and allocation

- Security labels form the lattice `Public ⊑ Secret` (`core.flowLattice`); a `flow { x : L ⇒ sink : L' }` clause is a checked contract whose sink is the result, a component of it (`result.1`, `result.f`) or an effect operation. Implicit flows are tracked by labelling every control dependence (the program-counter label); a match that cannot tell values apart (one irrefutable arm) adds none.
- `constant_time(secret?)` restricts the IR to instructions whose timing grade is independent of secret values; the checker uses a dedicated noninterference proof.
- `alloc<Region>` effects name allocation regions. `allocation ≤ 0` plus no `alloc` effect is a theorem: the backend emits no allocator, no collector, no refcount fields, and no finalizers. Every region has an explicit linear reset point.
- Concurrency never uses ambient shared memory. Session endpoints and linear buffers are the only communication primitives; `atom<L>` effects require a `1` capability for the location. Data races are thus unrepresentable.

---

## 4. Compiler architecture

### 4.1 Query engine — the compiler *is* a build system

The compiler is organized as a demand-driven, memoized query system, following the design of the [rustc query system](https://rustc-dev-guide.rust-lang.org/query.html) and [Salsa](https://github.com/salsa-rs/salsa), but keyed by **content hashes** rather than file paths or build identity. A query is a pure function:

```text
Query<K,V> : (K, QueryCtx) -> (V, ReadSet, Evidence)
```

`ReadSet` records every sub-query and every source byte read. `Evidence` records the proof certificates, solver inputs, pass log, and grade deltas produced. Results are stored in a content-addressed store (`BLAKE2b-256` keys) with `zstd` compression; the local store is file-based (`crates/hi-query/src/store.rs`, `objects/<hash>` and `refs/<key-hash>`), and the remote one speaks the [Bazel Remote API](https://github.com/bazelbuild/remote-apis) and the simple HTTP(S) CAS protocol from [Bazel remote caching](https://bazel.build/docs/remote-caching) (`crates/hi-build/src/remote.rs` via `ureq` + `rustls`). Because the key includes solver version, flag set, target triple, and the compiler binary's own hash, a change to any of them invalidates exactly the dependent subtree.

Core queries (non-exhaustive, but this is the real dependency spine):

```text
Parse(fileHash) -> CST
ExpandMacros(cstHash, macroWorldHash) -> CST'
ResolveNames(moduleSetHash) -> NameMap
Elaborate(nameMapHash, expectedType?) -> Core
CheckRefinements(coreHash, solverConfigHash) -> Cert
CheckEffects(coreHash) -> RowSummary
CheckGrades(coreHash) -> GradeSummary
CheckLinearity(coreHash) -> UsageSummary
CheckSessions(coreHash) -> ProtocolSummary
CheckTermination(coreHash) -> DecreaseCert
CheckLaws(lawSetHash) -> LawCert
EraseProofs(coreHash, certSetHash) -> EffIR
LowerEffects(effIRHash, handlerSetHash) -> GradedIR
Specialize(gradedIRHash, callSiteFacts) -> backend.Function
Optimize(mirHash, costModelHash) -> backend.Function
SelectInstructions(mir'Hash, targetHash) -> Lir
EmitObject(lirHash, targetHash) -> ObjectHash
Link(objectSetHash, linkScriptHash) -> ElfHash
ValidateTranslation(srcCoreHash, elfHash) -> ValidationCert
```

Parallelism is structural: independent queries, call-graph SCC waves, ISA encodings, and read-only domain passes are scheduled with Rayon (`rayon` in `crates/hi-query`, `crates/hi-mir`, `crates/hi-encode`, and `crates/hi-domains`). Determinism is enforced by sorting all map iterations by hash before hashing or emitting; thread count never affects output bytes.

### 4.2 IR stack

| Layer | Name | Purpose | What is preserved |
|---|---|---|---|
| 0 | `CST` | Concrete syntax, trivia, source spans | Everything, including comments and proof notes |
 1 | `SURF` | Name-resolved, macro-expanded surface AST | User syntax shape, attributes, source spans |
 2 | `CORE` | Dependent core: Π/Σ/effects/grades/proofs | Full semantic content; kernel-checkable |
 3 | `ELAB` | Constraint-solved core with metavariables filled | Elaboration evidence, solved implicit args |
 4 | `EFF` | Effects lowered to evidence passing / selective CPS | Effect rows as explicit dictionaries |
 5 | `GRD` | Cost/grade annotated, specialization decisions recorded | Grade algebra, handler identity, no-allocation facts |
 6 | `MIR` | Monomorphized, first-order SSA, explicit regions, linear tokens | Ownership, bounds facts, session state, representation hints |
 7 | `LIR` | Target-independent instruction DAG / e-graph | Cost annotations, cold/hot marks, constant-time marks |
 8 | `MCU` | Target machine instructions (LLVM IR or direct pseudoinstruction) | Debug locations, unwind info, cf-protection hints |
 9 | `OBJ` | ELF relocatable object | Relocations, symbols, COMDAT groups, sections |
10 | `LINK` | Final ELF executable / bare-metal image | Manifests, build-id, DWARF, SBOM |

**Invariant:** a pass may drop an annotation only by emitting an equivalent annotation in the next layer. `EraseProofs` is the single intentional exception; it records each erased proof as an optimizer fact in `GRD` before discarding the term.

### 4.3 Frontend passes (exact order)

| # | Pass | Action | Failure mode |
|---|---|---|---|
| F1 | `lex` | UTF-8 decode, NFC, tokenize with spans | Lexical diagnostic with caret + structured JSON |
| F2 | `parse` | CST via hand-written Pratt parser (parser generator only for bootstrap) | Parse error with expected-token set |
| F3 | `layout` | Resolve indentation into braces | Ambiguity error |
| F4 | `expand` | Hygiene-preserving macro expansion, staged `quote`/`unquote` | Hygiene violation |
| F5 | `names` | Module loading by hash, import alias resolution, shadowing check | Unresolved/duplicate name |
| F6 | `elaborate` | Bidirectional elaboration; pattern unification; constraint generation | Unsolved metavariable |
| F7 | `unify` | Higher-order pattern unification, proof-irrelevance-aware | Occurs check / rigidity error |
| F8 | `refine` | SMT refinement checking (both solvers); certificate emission | Counterexample model shown to agent |
| F9 | `effects` | Row unification, subeffecting, answer-type refinement | Unhandled effect at boundary |
| F10 | `grades` | Semiring constraint solving; grade inference | Unbounded grade where bound required |
| F11 | `linear` | QTT usage counting; borrow/region validation | Use-after-move, double-free, leaked linear token |
| F12 | `sessions` | Duality, progress, no-orphan-message checks | Protocol mismatch with send/receive trace |
| F13 | `capabilities` | Authority check for MMIO/privileged ops | Missing `cap` argument |
| F14 | `flow` | Information-flow lattice incl. implicit flows | Illegal flow with path witness |
| F15 | `termination` | Size-change + lexicographic metric check | Non-decreasing recursive call with model |
| F16 | `coverage` | Decision-tree exhaustiveness and inaccessibility | Missing/unreachable pattern |
| F17 | `laws` | Check `@[law]` theorems; feed e-graph rewrite set | Unproved law |
| F18 | `repr` | Validate sentinel/packing/unboxing hints against refinements | Invalid hint with counterexample |
| F19 | `core-check` | Small kernel re-checks `CORE` | Kernel rejection of elaborated term |
| F20 | `seal` | Hash module interface (types, effects, grades, laws, proofs) | — |

`F19` is the trust anchor: the equation compiler, tactic engine, and SMT frontend are all outside it.

### 4.4 Mid-end pass inventory

Every pass below is always on in release mode. Each has a diagnostic reason if it declines a function; "declined" is recorded in the manifest, not silently ignored.

#### Proof- and contract-driven

| Pass | Consumes | Transformation |
|---|---|---|
| `proof-rewrite` | erased equality proofs, laws over data | Rewrites calls matching a proved `@[law]` over data (map fusion) to its right side; rewrites `xs[i]` to the already-live `key` using `index xs i ≡ key`; rewrites dependent coercions to identity |
| `bce` | refinements, `Fin n` bounds | Deletes provably-safe bounds checks; pushes remaining checks to FFI boundaries only |
| `contract-specialize` | call-site preconditions | Generates a specialized version under stronger facts, then simplifies |
| `pre-minversion` | `requires`/`ensures` summary | Specializes callees for facts known at their call sites (static dispatch, no guard); a guard is emitted only for facts that depend on run-time input |
| `dead-total-dce` | totality | Deletes computations whose result is unused; legal because nontermination is observable in C but excluded here |
| `speculate-pure` | effect row absence (`io`, `atom`, `time`, `div`) | Hoists/duplicates pure computation across branches and loops |
| `licm` | dominance, natural loops, effect rows | Finds natural loops from back edges, creates or reuses a preheader, and hoists pure loop-invariant definitions there; calls, traps, phis and runtime capabilities stay in the loop |
| `law-egraph` | law set | Adds proven equations to e-graph; saturates; extracts by grade cost |
| `smt-peephole` | refinement context | Proves local equivalences without algebraic laws; emits certificate |
| `check-erasure` | proof certificates | Removes all proof terms and verifies no runtime value depends on them |

#### Effect-driven

| Pass | Consumes | Transformation |
|---|---|---|
| `evidence-inline` | known handler identity | Replaces effect operation with handler body; deletes row dictionary |
| `effect-fuse` | `state<S>` operations | Coalesces `get`/`put` chains into register updates; one write at region exit |
| `exn-to-join` | `exn<E>` row | Lowers `throw` to a branch to a cold join point; omits `.eh_frame` when no effect needs unwinding |
| `modref-precise` | effect row | Marks a call as clobbering exactly its row; enables load sinking/CSE across calls |
| `no-alloc-verify` | `allocation ≤ 0` | Proves absence of allocation; enables stack-only frame layout |
| `cold-layout` | `exn` coldness | Outlines and lays out failure paths separately; hot path contiguous |
| `io-syscall-lower` | `io` operations | Direct syscall ABI lowering with zero intermediate buffers where refinements allow |
| `atom-linearize` | `atom<L>` specs | Inserts only the required fences; removes fences when every array the section touches is unique |
| `session-lower` | session endpoints | Compiles protocol states to message passes/channel ops; removes endpoint tokens after last use |
| `handler-specialize` | handler set and `multishot` modifier | Monomorphizes each distinct handler instantiation; multi-shot clauses call reusable continuation workers, open rows retain a static dictionary |

#### Ownership- and representation-driven

| Pass | Consumes | Transformation |
|---|---|---|
| `alias-eliminate` | `1` multiplicities | Replaces alias analysis with a proof: no two live linear references may alias |
| `inplace-update` | consumed-then-returned unique buffer | Converts functional updates of unique arrays (linear and with no other reference; the kernel re-checks uniqueness) into in-place mutation, and builds the constructor an arm of a match on a unique local returns in the matched cell (cell reuse) |
| `lifetime-place` | linear usage points of unique values | Exact deallocation/stack-slot lifetime at the last use of a unique linear value; no roots, no refcounts, no barriers, no finalizers |
| `stack-color` | `stack ≤ k` grade | Colors non-overlapping linear lifetimes; checks bound after coloring |
| `region-arena` | `alloc<Region>` | Assigns allocations to arenas; emits reset at linear lifetime end, or the evacuation of a result holding region memory (type-directed copy that preserves sharing, slid to the region's base) |
| `unbox` | singleton/proof fields | Removes all proof fields; packs `Fin n` to minimal width |
| `sentinel-repr` | `repr[sentinel(n)]` + bound proof | Encodes sum as a single word using the impossible value `n` |
| `tag-minimize` | datatype reachability | Removes redundant tags; uses constructor disjointness from refinements |
| `copy-elide` | linear move chain | Erases copies of moved linear tokens and their payloads |

#### Cost-, grade-, and profile-driven

| Pass | Consumes | Transformation |
|---|---|---|
| `grade-propagate` | cost semiring | Computes exact/worst-case grade per function and call path |
| `unroll-by-grade` | `c ≤ k` | Fully unrolls when `k` is small and I-cache budget allows |
| `branch-shape` | grade + profile | Chooses branchless (`cmov`/`csel`) vs. branchy per basic block |
| `vectorize` | `Vect n` index + alignment refinements | SIMD at the exact vector width of the target CPU (§5.1) with provably safe prologue/epilogue or no scalar tail |
| `reg-pressure` | grade + linear lifetimes | Bias register allocation toward values with high downstream grade |
| `inline-budget` | cost summary | Inlining decision uses total grade, not a magic constant |
| `superopt-block` | hot-block marks | Enumerates shorter straight-line sequences and BDD-proves bit-vector equivalence for every input; picks the lowest-grade candidate |
| `simd-synth` | vectorizable blocks | Synthesizes SIMD sequences in the style of [Minotaur](https://dl.acm.org/doi/10.1145/3689766) |
| `wcet-report` | stack/cost/time grades | Emits machine-readable worst-case execution estimate and proof |
| `size-budget` | I-cache grade | Rejects/vetoes specializations that exceed declared code-size budget |

#### Constant-time and security

| Pass | Consumes | Transformation |
|---|---|---|
| `ct-restrict` | `constant_time(secret?)` | Replaces the rewrite rule set with a constant-time subset; rejects unsupported instructions |
| `ct-branchless` | secret labels | Eliminates secret-dependent branches and memory addresses |
| `flow-check-ir` | flow labels on IR values | Re-verifies noninterference after each mid-end pass |
| `cap-strip` | capabilities | Removes unused capability-carrying registers before ABI lowering |
| `cf-protect` | target feature | Marks or instruments control flow for CET/BTI; landing pads are emitted only when the target CPU enforces them and the code has indirect branches |

### 4.5 Pass manager and validation contract

The pass manager treats optimization as **cost-directed equality saturation with certified extraction**, not as a fixed ordered list of rewrites:

1. Law-derived and SMT-proven rewrites are added to an e-graph ([egg](https://dl.acm.org/doi/10.1145/3434304), [egglog](https://ztatlock.net/pubs/2023-pldi-egglog/2023-pldi-egglog.pdf), [guided saturation](https://dl.acm.org/doi/10.1145/3632900) ideas implemented in Rust in `crates/hi-mir/src/aegraph.rs`).
2. A cost function combines the grade algebra with profile weights, I-cache pressure, register pressure, and target latencies.
3. Extraction picks the lowest-cost equivalent term; ties are resolved by deterministic hash order.
4. Every extracted rewrite emits a `ReflCert`: the digests of the source and target MIR bound to the proof its claim checker re-checks (a value-graph proof, `crates/hi-vg`, under the function's facts).
5. When the LLVM path is used, llc's machine code is lifted and proved equal to the MIR it was given (x86-64, AArch64 and RISC-V); a function not proved stays unverified, which `--strict` rejects.

If validation fails, the compiler does not "fall back silently": it emits a `VALIDATION_FAILED` diagnostic with both IR fragments and refuses to produce a release artifact. `--opt=0` disables all optimization but still runs all *checks* and the uniqueness-based in-place update, a lowering on which a program's asymptotic cost depends.

### 4.6 Backends

Three code-generation paths are available:

0. **Custom semantic backend (primary, release).** `crates/hi-mir`, `crates/hi-encode`, and `crates/hi-codegen` consume checked CORE terms directly. The backend builds SSA with virtual registers, then runs whole-module inlining of small workers followed by a Rayon wave-parallel fixed-point suite of bounded typed equality saturation with latency/work-cost extraction, persistent versioned per-function e-graph/saturation/extraction queries, natural-loop LICM with preheader insertion, dominator-based constant propagation, algebraic identities, strength reduction, bounded BDD-proven superoptimization of straight-line windows, effect-aware GVN/PRE, global CSE, dead-code elimination, self tail-call elimination, branch specialization, and cold-path block layout. Effect handlers are compiled away before it by evidence passing (choices.md C17), and closures by defunctionalization (C22). Each function's pipeline is a persistent query keyed by its canonical text and context and stored in the compile's content-addressed store (`hic --cache-dir`, in memory without it). Refinement and proof facts are attached as `Facts`; effect rows mark only abortive effects cold. The allocator uses call-aware and clobber-aware live intervals at levels 1–3 and PBQP reductions at level 4, preferring callee-saved registers for values live across calls, coalescing non-interfering move pairs, and rematerializing spilled constants at their uses. Target-specific encoders emit x86-64, AArch64, RISC-V64, eBPF, and Wasm machine code with relocated branches, aligned frames, and non-overlapping spill slots. This is the default for `--emit=elf` and is the only path that uses the full HILANG semantic contract for optimization.
The executable expression surface includes arithmetic, signed comparison, bitwise and shift operators (`&`, `|`, `^`, `<<`, `>>`), logical operators (`&&`, `||`, `∧`, `∨`, `!`, `¬`), unary negation, tuples/projections, `match`, local lambdas, multi-argument calls, effect handlers with per-label dispatch, and exponentiation (`**`) with both constant and runtime exponents.

Closed declarations are evaluated by the compiler's CORE interpreter after effect lowering, so handlers follow their source semantics; the results are attached as backend facts. Before encoding, `ValidateModule` independently checks operand shapes, definite register assignment across clobbers, call arity, branch targets, stack slots, the absence of effect rows, and register typing, and records a deterministic validation hash in the manifest. Every artifact carries a manifest grade report with `cost_bound`, `stack_bound`, `footprint_bound`, `energy_bound`, `bandwidth_bound`, `latency_bound`, `reliability_bound`, `size_bound`, `zero_copy`, `safety_checks`, and `no_gc_rc`, derived from backend instruction, spill, frame, and size counters.
When a decoded declaration lacks an effect summary, the backend reconstructs it from the CORE body and assigns canonical, sorted evidence slots to closed rows; these slots drive effect-directed hints and are reported via `evidence_slots`.
`--opt=0` keeps semantic facts, validation, allocation, encoding and the in-place update of uniquely owned values but disables the rest of the rewrite suite; levels 1–4 enable the fixed-point SSA optimizer. The CLI default is level 4 — every optimization (A15).
The custom backend emits complete Wasm modules for `wasm32-wasi`, `wasm32-wasi-threads` and `wasm64-wasi`, with direct and table-indirect calls, structured control flow, tail calls (`return_call`), and WASI `proc_exit`.
Handlers are resolved at compile time (no handler environment exists at run time), so no register is reserved for one; the encoders keep R10/R11 (x86-64), x8/x16/x17 (AArch64), t0–t2 (RISC-V) and r4/r5 (eBPF) as scratch and expose every other allocatable register, plus the FP registers for binary64 values, to the allocator (`docs/architecture/backend.md`, Code generation).

1. **LLVM path (selectable, optimized).** The backend's optimized SSA MIR is written as textual LLVM IR (`crates/hi-codegen/src/llvm.rs`, zero native LLVM FFI bindings); `llc` and `ld.lld`, when installed, compile and link it. Available with `--backend=llvm` and `--emit=llvm`.
2. **Native ELF writer.** The deterministic Rust ELF64 writer and static linker (`crates/hi-codegen/src/elf.rs`, `crates/hi-codegen/src/link.rs`) package custom-backend machine code into relocatable objects and final images. It remains the binary-format layer for release artifacts.
Research basis: typed equality saturation ([egg, POPL 2021](https://arxiv.org/abs/2004.03082), [egglog, PLDI 2023](https://arxiv.org/abs/2304.04332)), grade-guided extraction ([DialEgg, CGO 2025](https://www.azizzayed.com/publications/dialegg/zayedcgo24.pdf)), effect-aware GVN and partial redundancy elimination ([VanDrunen & Hosking, CC 2004](https://hosking.github.io/links/VanDrunen+2004CC.pdf)), live-interval SSA register allocation ([Wimmer & Franz, CGO 2010](http://www.christianwimmer.at/Publications/Wimmer10a/Wimmer10a.pdf)), and PBQP reductions ([Buchwald et al., CC 2011](https://pp.ipd.kit.edu/uploads/publikationen/buchwald11cc.pdf)), hot/cold layout ([BOLT](https://arxiv.org/html/1807.06735v2)), row-indexed evidence passing for algebraic effects ([Leijen, Koka](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/algeff.pdf), [Xie & Leijen, generalized evidence passing](https://xnning.github.io/papers/multip-tr.pdf)), and refinement-directed check elimination ([Xi & Pfenning, PLDI 1998](https://www.cs.cmu.edu/~fp/papers/pldi98dml.pdf), [Liquid Types, PLDI 2008](https://patrickrondon.com/research/papers/liquid-types-pldi08.pdf)). Levels 1–3 use call-aware linear scan with coalescing and rematerialization; level 4 uses deterministic PBQP reductions with R1/R2/RN rules and a legality fallback. Tail-resumptive and multi-shot handlers lower to canonical evidence and continuation workers. The fixed-point optimizer includes natural-loop LICM, BDD-proven bounded superoptimization, and persistent e-graph plans; all 52 semantic domain suites are executable through `hitest --domains`.

All paths must produce observably identical programs; the differential test suite (§8.3) compares their observable effects and contract-level results, not byte-for-byte.

The executable differential gates compare independent executions of one program: native code against the backend's reference interpreter on the unoptimized MIR (`hitest --mode property`, the compiler's testdata and arithmetic fuzz tests), and `hitest --mode differential` compares the custom backend with the LLVM backend (`--backend=llvm`; skipped when `llc`/`ld.lld` are not installed). LLVM is not the release backend: it compiles the custom backend's optimized MIR, and its machine code is validated as in §4.5. Self-hosting (`hiboot` / `hi1` / `SEC-10-SELFHOST`) is intentionally excluded from scope; the Rust 2024 23-crate workspace is the canonical compiler implementation.
Every obligation is discharged by an in-process certificate that the kernel replays (choices.md C4): Fourier–Motzkin refutations, Chvátal–Gomory cuts and integer case splits (complete for the problems the Omega test decides), and product lemmas (u·v ≥ 0 from proved u ≥ 0 and v ≥ 0, x·x ≥ 0) for nonlinear terms. Check derives every verification condition of a body itself — the declaration's result refinements and `ensures` pushed into branches, call arguments against the callee's parameter refinements and `requires`, refined lets, casts, `assume`, Nat-typed subtractions — together with the hypotheses that hold where it arises (parameter refinements, `requires`, let definitions, branch conditions of both polarities, match patterns, the refinements and `ensures` of callees' results); each must be covered by an obligation whose certificate replays under hypotheses drawn from that set. Theorem proofs are checked against the goal and hypotheses the kernel derives from the statement: `refl` (sides normalize equal), `sym`, `trans` (relations compose soundly), `congr`, `assumption` (a hypothesis in context), certificates, `simp` (a replayed rewrite trace of hypothesis equations, unfoldings of total pure functions and earlier unconditional laws), and structural `induction` over Nat or data with the kernel-built motive; `coinduction` is rejected, the refinement logic having no coinductive goals. With `--solver=z3`, `cvc5` or `both`, each obligation and its hypotheses are translated to SMT-LIB2 and sent to the installed solvers; `unsat` confirms it, a `sat` answer is a hard error carrying the solver's model, and an absent solver or an `unknown` answer is reported in `W.SOLVER` diagnostics. Per-obligation decisions are summarized in `I.SOLVER`.

Theorems about inductive data are proved by tactics whose every step the kernel replays (choices.md C12). `induction x` (on a Nat or any inductive type, a family's index arguments implicit) builds the motive from the goal and the hypotheses that mention `x`, with one case per constructor and an induction hypothesis per recursive field, the fields typed at `x`'s type arguments; `cases x` is the same eliminator with the hypotheses unused. `simp` rewrites with the named laws, the hypotheses (an equation is oriented so it never adds function calls), the axioms of the array, string and character builtins, and the equation lemmas of total functions (pure but for allocation, which changes no value): an application unfolds to its definition's cases, each guarded by its condition, with the cases the hypotheses refute dropped; a recursive definition whose case the arguments do not decide stays folded unless an argument is a constructor (smart unfolding), so unfolding ends. Class methods of a known instance unfold to the instance's definition (`le` at `ordInt` is `≤`). A `match` on a call of such a function evaluates the call by its definition (again for a call it yields, to a bounded number of calls in all) and selects the arm, so a definition over the result of another (`parseInt`, `showInt` on literals) evaluates; a branch whose evaluation stops there (a `match` on a call it does not decide) is left out when the hypotheses refute its condition, and otherwise the application does not unfold. `/` and `%` are truncating division, evaluated on constants and otherwise a bounded quotient atom. After unfolding, each case is simplified under its own guard and the hypotheses: comparisons they decide become true or false, an equation `f(…) = t` in the context replaces `f(…)` (congruence by substitution), and the result refinements of the functions applied are facts (a Nat projection is non-negative, a Bool is 0 or 1; array and string lengths are non-negative, a byte lies in 0–255, distinct string literals differ). A builtin's axioms are guarded equations that hold wherever it does not trap: read over write (`array_get (array_set a i x) j` is `x` for `j = i` and `array_get a j` for `j ≠ i`, both in bounds), the lengths of `array_set`, `array_new` and `array_resize` and the elements of a new or resized array, the length and bytes of a concatenation, a slice and `string_of_bytes`, the associativity and unit `""` of concatenation, a whole slice, `string_eq` as equality, `char_code` and `char_of_code` as the identity on code points; on literals the builtins evaluate. Lengths in a guard are reduced by the same axioms, so guards are arithmetic. A step rewrites one application, splitting each comparison that mentions it by the cases (the residual case, under the negation of the others, keeps it), so the comparison's own context decides the guards; simp takes a step only when it removes the application. A step names the application it unfolds, so replay does not depend on how atoms sort, and a renamed (imported) proof replays unchanged. With no tactics left, `auto` tries the hypotheses, the arithmetic procedure, simplification closed by it, the same with the hypotheses that apply definitions reverted into the goal (so an induction hypothesis about a call the goal has unfolded is simplified alongside it), and finally case analysis on a variable of a data type, two levels deep. `exact l` closes a goal by the laws named. `std` proves its laws this way: list append/length/map/filter/fold laws and map fusion at every element type, sort (a permutation by occurrence counts for every equality and order, and sorted at Int), vector push/set/get laws, string length/byte/concatenation/slice laws and literal evaluations, the builder's content, `join sep (split sep s) = s` and `parseInt (showInt n) = Some n` for every Int `n`, persistent-map lookup-after-insert and insert-insert, the run-length round trip `decode (encode xs) = xs`, LTL monitor soundness for `LTrue`, `LFalse`, `Holds p` and `Always (Holds p)`, and the sparse-tensor, quantized, consensus and transaction laws.


## 5. Targets, ELF emission, and freestanding binaries

### 5.1 Target matrix

A target is a triple **and** a CPU. `--target-cpu` names the CPU: `native` (the default; the machine running `hic`, read from the kernel's CPU description), a named level (`x86-64`, `x86-64-v2`, `x86-64-v3`; `armv8-a`, `armv8.1-a`, `armv8.9-a`; `rv64gc`, `rva22u64`, `rva23u64`), or either followed by comma-separated `+feature`/`-feature` edits. `native` exists only when the triple names the host's architecture and OS; cross and freestanding builds must name their CPU, because there is no portable default to fall back to. The resolved, sorted feature list is a compiler input: it is part of every query hash, the artifact manifest and the `hibuild` action key. Wasm and eBPF triples fix their machine: the engine's instruction set is the triple.

The features the backend uses, each selecting instructions at compile time with no run-time check, are:

| Architecture | Feature | Code it enables |
|---|---|---|
| x86-64 | `popcnt` | `popcnt` for the `popcount` builtin |
| x86-64 | `lzcnt` | `lzcnt` for `clz` |
| x86-64 | `bmi1` | `tzcnt` for `ctz`, `andn` for `a & ~b` |
| x86-64 | `bmi2` | `shlx`/`sarx`: variable shifts with the count in any register, so `rcx` stays allocatable |
| x86-64 | `avx2` | 4 × 64-bit vector lanes (`ymm`) in vectorized loops and reductions |
| aarch64 | `lse` | single-instruction atomics (`ldaddal`, `casal`) instead of exclusive-monitor loops |
| aarch64 | `cssc` | `cnt`/`ctz` on general registers for `popcount`/`ctz` |
| riscv64 | `zba` | `sh1add`/`sh2add`/`sh3add` for address arithmetic |
| riscv64 | `zbb` | `cpop`/`clz`/`ctz`, `andn` |
| riscv64 | `zicond` | branch-free `czero.eqz`/`czero.nez` selects |

Without a feature the backend selects the best baseline sequence for the named CPU; it never emits both.

| Triple | ABI | Notes |
|---|---|---|
| `x86_64-unknown-linux-gnu` | SysV AMD64 | static, no dynamic loader; instruction set from `--target-cpu` |
| `aarch64-unknown-linux-gnu` | AAPCS64 | static, no dynamic loader; instruction set from `--target-cpu` |
| `riscv64-unknown-linux-gnu` | RISC-V LP64 | static, no dynamic loader; instruction set from `--target-cpu` |
| `x86_64-unknown-none-elf` | custom | Freestanding; no interpreter, no dynamic section |
| `aarch64-unknown-none-elf` | custom | Exception vectors from `handler h : interrupt<n>` declarations |
| `riscv64-unknown-none-elf` | custom | SBI calls via `cap<SBI>`; vectored `stvec` from `interrupt<n>` handlers |
| `wasm32-wasi`, `wasm64-wasi` | WASI preview1 | 32-bit or memory64 linear memory |
| `wasm32-wasi-threads` | WASI preview1 + wasi-threads | shared memory imported from the host; `spawn` is a real thread |
| `bpfel-unknown-none` | eBPF | a libbpf-loadable object (choices.md C19) |

Triple handling follows the general LLVM cross-compilation model ([Clang cross-compilation docs](https://clang.llvm.org/docs/CrossCompilation.html)); bare-metal target conventions mirror the approach used by `*-unknown-none` targets in mainstream toolchains.

### 5.2 Linux ELF output

The linker emits the smallest image the kernel loads directly, because every byte of loader work is run-time cost:

* No `PT_INTERP`, no dynamic section, no GOT/PLT, no dynamic relocations, no IFUNC/`IRELATIVE` resolvers: the kernel jumps straight to the entry point. Every call target is resolved at link time.
* `ELF64_Ehdr` with `e_ident` deterministic (no timestamp; `EI_OSABI` from the triple). Linux images are static position-independent executables (`ET_DYN` at address 0): the code is PC-relative, so a randomized base costs nothing. Freestanding images are `ET_EXEC` at a fixed address.
* Program headers: `PT_PHDR`, a read-only `PT_LOAD` holding the headers, the GNU property note and `.eh_frame`, an R+X `PT_LOAD` holding the code (and further `PT_LOAD`s for data the program has), `PT_GNU_EH_FRAME`, `PT_GNU_STACK` (non-executable), and on x86-64 `PT_NOTE` + `PT_GNU_PROPERTY` carrying `GNU_PROPERTY_X86_FEATURE_1_AND` (IBT with `+ibt`: every indirect-branch target starts with `endbr64`; SHSTK with `+shstk`: every return matches its call; absent without either) and `GNU_PROPERTY_X86_ISA_1_NEEDED` (the micro-architecture level the target CPU's features require).
* Non-allocated sections: `.note.gnu.build-id`, `.note.hilang.manifest` (with the resolved target CPU), the DWARF sections, the symbol table and `.shstrtab`; they are never mapped into the process.
* Build-id is `BLAKE2b-256` of the final content-addressed inputs, including the resolved CPU features, not of a timestamp; two identical builds are byte-identical.
* Debug info is DWARF 5 (line table, subprograms, parameters with location lists, inlined calls as `DW_TAG_inlined_subroutine`) plus `.eh_frame`. Proofs, effect rows, grades, regions and erased parameters come from the manifest, which `hidap` (§6.1) reads to show ghost state without affecting run time.

### 5.3 Freestanding / bare metal

Freestanding mode (`--target=*-unknown-none-elf`):

* No libc, no dynamic linker, no `PT_INTERP`, no `.dyn*`, no `PT_DYNAMIC`.
* A generated `_start` (arch-specific) sets up the stack, clears `.bss`, copies `.data` from its load address, calls the entry function, and passes its result to `hi_halt`, which powers the machine off where the platform has a protocol for it and parks the core otherwise.
* Device memory is reached only through `mmio_read*`/`mmio_write*` with a `cap<MMIO(base, len), Rights, Role>` the platform grants the entry or a handler (choices.md C20).
* Interrupt/exception vectors are declared as effect handlers for `interrupt<n>`; the compiler emits vector tables and trampolines with the exact ABI the target requires.
* The runtime's stack is 1 MiB; a `stack ≤ k` grade bounds the frames statically, and no run-time stack check is emitted.
* The arena is a fixed `.bss` region sized by `--arena`, else by the entry's proved allocation bound, else 64 MiB (choices.md C6); exhaustion traps with 71.
* `riscv64`: SBI calls (`sbi_call`, `sbi_value`, std::sbi) require a `cap<SBI>`; `x86_64`: `_start` builds and loads the IDT; `aarch64`: `_start` sets `VBAR_EL1` (choices.md C15).
* Final firmware images (`--image bin|--image hex`) are produced by our own object-to-image step (no external `objcopy` dependency).
* Freestanding ELF images carry DWARF and the manifest; `.bin`/`.hex` images hold the loadable bytes only.

---

## 6. Toolchain and build system

### 6.1 Command-line surface

All 54 tools (10 core tools + 44 specialized domain tools) are dispatched by the unified Rust 2024 multicall binary `hilang` (`crates/hi-cli`, with symlinks installed in `dist/bin/`), sharing the query engine and the hash language.

| Command | Purpose |
|---|---|
| `hic` | Compiler driver: parse/elaborate/check/optimize/emit/link. `--emit=elf\|obj\|asm\|llvm\|check` (`check` stops before code generation; the output is the manifest) or a domain artifact (`analog\|cgra\|dap-ghosts\|ebpf\|edge-placement\|energy-placement\|failover-plan\|fhe\|isabelle\|ivc\|k-semantics\|litmus\|llm-grammar\|magic\|mealy\|mpc\|neuro\|p4\|parse-trace\|pcc\|pim\|plonk\|proof-atoms\|proof-state\|protocol\|provenance\|proverif\|qasm\|qnn-milp\|qnode\|qualification\|r1cs\|rt-evidence\|rt-schedule\|snn-ir\|spirv\|surface\|symexec\|unikernel\|validation-suite\|verilog\|wasm\|wasmfx\|wit`), `--backend=custom\|llvm`, `--target=triple`, `--target-cpu=native\|<level>[,+feat\|-feat…]`, `--freestanding`, `--image=bin\|hex`, `--arena=<bytes>`, `--opt=0..4`, `--solver=z3\|cvc5\|both\|kernel`, `--strict`, `--library`, `--separate`, `--module-path`, `--link`, `--profile-generate`/`--profile-use`, `--cache-dir=DIR`, `--explain`, `--profile`, `--manifest`, `--worker` |
| `hibuild` | Hermetic build tool (§6.2): Starlark planning, CAS, remote cache/execution, workers, sandboxes, cross builds, reproducible images |
| `hils` | LSP 3.18 language server over stdio or TCP (every connection its own client): incremental document sync; diagnostics from the parser, elaborator, kernel, open obligations and the hilint rules; hover with types, multiplicities, effects, grades and proof state; definitions and references across imports; references-based rename that refuses captures; completion of the binders in scope, the declarations and a module path's names, filtered by the typed prefix; signature help; inlay hints for inferred types, rows and grades; semantic tokens (full and range) marking ghost and proof text; document and workspace symbols; document and range formatting as `hifmt`; code actions carrying the lints' fix-its |
| `hidap` | Debug Adapter Protocol adapter (specification.md §7.3): debugs the compiled executable natively under ptrace — DWARF 5 line-table breakpoints by line and function (`int3`), next/stepIn/stepOut by single-stepping with `.eh_frame` frame addresses, all-stop threads, pause, stack traces with inlined calls as frames (`DW_TAG_inlined_subroutine`), parameters from their location lists, conditional, hit-counted and log-point breakpoints and an expression evaluator over the frame's variables, parameters assigned in their register or stack slot (or the slot a callee saved the register in) — with Proof/EffectRow/Grade/Region scopes from the binary's manifest; targets the host cannot run (Wasm, other ISAs, freestanding) run under the reference interpreter, which stops at source function calls, and the launch response says so |
| `hitest` | Test runner (`crates/hi-verify`). Imports search explicit `--module-path` directories, then the suite directory (the containing directory for a single file), with the compiler's workspace package resolution. Program modes check every positive source and fail on analysis errors; only program roots, not their imported dependencies, run as standalone executables.<br>• `unit`: analysis and kernel check of every source.<br>• `cross` (`--cross=<triples>\|all`): run on x86-64 natively, the freestanding x86-64 emulator (`crates/hi-emu/src/x86emu.rs`), wasm32/wasm64 under node, the eBPF VM (`crates/hi-emu/src/bpf.rs`), aarch64/riscv64 under qemu-user, compared with the native run. A target is skipped only for a capability its entry in the declared feature matrix lacks — a build error that is a `LimitError` for it, or a run needing argv, output or a separate stderr it lacks; any other build or run difference fails.<br>• `property`: `@[property]` functions of Int/Nat/Bool parameters, on boundary then seeded random inputs that the parameters' refinements admit. The inputs run under the backend's reference interpreter and natively, which must agree; counterexamples are shrunk.<br>• `golden`: exit status and stdout against a `.golden` sidecar; `--update` rewrites it.<br>• `fuzz`: coverage-guided over the backend's block counters for one-Int-argument programs. A signal or a hang is a crash; documented traps are not.<br>• `metamorphic` (§25.3): every opt level, let-introduction, branch inversion and dead-code insertion must keep behaviour.<br>• `repro` (§8.5): byte-identical across Rayon thread counts (1 vs 4), environment and source path.<br>• `kernel`: the `kernel/accept`, `kernel/reject` corpus; a reject entry must fail elaboration or the kernel (E.ELABORATE/E.CHECK) with the diagnostic it declares.<br>• `reject`: every `reject/*.hi` fixture, and every other suite source with an expect-error line, declares its diagnostic in a `// expect-error: CODE [kernel-code=K] [line=N] [message="…"]` line (an omitted kernel-code or line declares the diagnostic has none) and must fail `--emit=check` with exactly it; acceptance, a syntax error or any other rejection fails. A source declaring its rejection never runs as a program: the program modes (`cross`, `golden`, …) assert its rejection instead.<br>• `differential`: custom vs LLVM-compatible backend (skipped only for an untranslated LLVM construct).<br>• `cost`: interpreter-measured IR blocks within the entry's declared `[N]` grade.<br>• `conformance`: the audit of `docs/reference/conformance-audit.md`, each requirement's status computed by its live probe and Cargo tests (`crates/hi-verify/src/conformance.rs`); `--update` rewrites the document.<br>• `--domains`: the foundational suites (parse, check, codegen, validation of each executable's manifest) and one suite per domain tool; a tool that measured nothing in the sources is a skip, not a pass. |
| `hifmt` | Deterministic formatter (idempotent, hash-stable output) |
| `hilint` | Lints over the elaborated CORE module, each with a fix-it (`--fix` applies them): unused bindings, shadowing (renames the inner binder and its uses), refinements the kernel proves from the base type alone, match arms coverage shows unreachable, declared effect labels the body never performs, and functions the kernel accepts as `total` but that are not declared so |
| `hidoc` | Documentation generator from `///` docs plus extracted types, laws, effects, and grades |
| `hirepl` | Incremental REPL: the session is a chain of modules, each opening the one before it pinned by its source hash, so each module is elaborated and checked once and an input elaborates only itself; declarations join the session after checking; expressions of any type run under the backend's reference interpreter and print with their `Display` instance (`:type` shows a type, `:{ … :}` reads multi-line input); never used for release artifacts |
| `himanifest` | Inspect/verify `.note.hilang.manifest`: re-hash inputs, re-check certificates, verify SBOM |

`hitest --domains` is theorem-level for the mechanizable core: CORE kernel certificates and QTT/effect checks, BDD bit-vector equivalence in the superoptimizer, in-process QF_LIA decisions, backend SSA validation certificates, and deterministic parser/formatter round trips. Its result hashes bind each suite to those certificates. The specialized domain tools for quantum, neuromorphic, AMS, distributed, agent, and similar research domains are formal obligation extractors and static verifiers; they are not independent theorem-prover formalizations of every §13–§52 research claim. Those residuals are reported explicitly rather than represented as full mechanized proofs.

### 6.2 Build system design

`hibuild` is an applicative planner with dynamic subplans — the distinction from monadic vs applicative builds in [Build systems à la carte](https://www.microsoft.com/en-us/research/uploads/prod/2018/03/build-systems.pdf) and the 2025 "postmodern build system" analysis. The plan is computed from Starlark files, serialized, hashed, and executed by a separate engine; no evaluator must stay alive during execution.

Core model:

```text
Action = {
  inputs:    MerkleSet<BlobHash>,
  outputs:   Set<Path, BlobHash>,
  command:   [String],
  env:       Map<String,String>,
  tools:     MerkleSet<ToolHash>,           # compiler/solver/linker binaries
  platform:  Triple + CPU features,
  sandbox:   namespace + seccomp + readonly toolchain
}
ActionHash = BLAKE2b-256(canonical_cbor(Action))
```

Two stores, matching Bazel's split ([remote caching docs](https://bazel.build/docs/remote-caching)):

* **Action cache**: `ActionHash -> ActionResult` (output digests, stdout/stderr, timing, grade report).
* **CAS**: `BlobHash -> bytes`, compressed with `zstd` (`crates/hi-build/src/cas.rs`).

Remote execution speaks the [Bazel Remote APIs](https://github.com/bazelbuild/remote-apis) (gRPC via `tonic`/`prost` in `crates/hi-build/src/reapi.rs`) and the bazel-remote HTTP(S) `PUT /ac/<hash>`, `GET /cas/<hash>` protocol (`ureq` + `rustls` in `crates/hi-build/src/remote.rs`), both with SHA-256 blob digests (REAPI v2's default digest function), so any REAPI server — Buildbarn, BuildBuddy, bazel-remote, EngFlow or `hibuild serve` — is a cache or an executor (choices.md C7). HILANG's own identities stay BLAKE2b-256: a cached action is the REAPI `Action` whose input root holds only the action's canonical key material, its result records the BLAKE2b digest of each output, and every blob received is checked against both digests. `hibuild serve` implements the whole API: `output_paths` and the v2.0 `output_files`/`output_directories` (directories returned as topologically sorted `Tree`s with their root `Directory` stored too), output symlinks, `working_directory`, and input symlinks (relative targets inside the input root; `SymlinkAbsolutePathStrategy` is `DISALLOWED`). Local execution reuses the same interface, so there is one code path. Sandboxing uses Linux namespaces and seccomp; each action sees only its declared inputs, a read-only toolchain, and a private tmpfs. This gives the "unknown input xor unknown output" property that Nix achieves with derivations, but with per-action granularity.

Because compiler startup would otherwise dominate fine-grained actions, `hibuild` implements [persistent workers](https://bazel.build/remote/persistent): one long-lived `hic --worker` process per (tool hash, platform) serves many one-file actions, reusing the query cache but never reading another build's previous products. This avoids the tension described in the 2025 analysis between coarse "whole program" builds and per-module overhead.

Additional properties:

* **No build identity.** Cache keys contain no branch name, workspace path, or "previous build" notion. Two projects with identical inputs share results.
* **Monadic where needed.** Proof synthesis and solver-driven specialization can change the action graph based on results; these are expressed as dynamic subplans with placeholders, so the outer plan stays serializable and remote-executable.
* **Lockfiles** (`hi.lock`) pin every package version read, source hashes, tool hashes, solver versions, target triples, and law-set hashes. No floating versions.

**Packages.** A package is a tree of HILANG modules with a manifest, `hi.pkg`, at its root (Starlark without `load`):

```python
package(name = "app", version = "0.1.0")
require(name = "geom", version = "1.2.0", path = "../geom")
require(name = "json", version = "2.1.0", url = "https://…/json-2.1.0.tar.gz", sha256 = "…", strip_prefix = "json-2.1.0")
require(name = "bits", version = "0.3.1", git = "https://…/bits.git", commit = "4f2a…")
```

A package name is one identifier and owns that module namespace: package `geom` provides `geom` (`geom.hi`) and every `geom::…` module (`geom/a/b.hi` for `geom::a::b`), and no other package or workspace source may define a module under it. A module imports only the standard library, its own package's modules and those of the packages its manifest requires; the workspace's sources import the packages the workspace manifest (`hi.pkg` beside `BUILD.hi`) requires. Versions are semantic versions and requirements are lower bounds: resolution is [minimal version selection](https://research.swtch.com/vgo-mvs) over every version the requirement graph reaches, selecting the highest version required of each package, and requirements on different compatibility lines (major versions; minor versions below 1.0.0) are an error. Sources are a directory relative to the requiring local package, a git commit (a full object id; branches and tags move) or an HTTP(S) archive (tar, tar.gz or zip) pinned by its SHA-256 (fetched over `ureq` + `rustls`). A fetched tree is vendored into the CAS of the workspace's store directory — `workspace(cache = "<dir>")` in the workspace manifest, relative to it or absolute, default `.hicache`, read alike by `hibuild`, `hic`, `hils` and `hiprov` — under its tree digest, the BLAKE2b-256 of the canonical CBOR map from each file's path to its digest, and `hi.lock` pins every version read to that digest: a pinned package is read from the CAS without network access, and fetched bytes that differ from the pin fail the build (a version's content never changes). Local packages are workspace code: their digests are recorded and checked by `--verify-lock` like workspace sources. A HILANG action's inputs include the module sources of the packages its sources import, transitively, so a changed dependency changes exactly the affected action keys; the compiler resolves a package-owned import in that package's root alone (`hi_compiler::Options::packages`). `hic` and `hils` need no flag and no `hibuild` run for this: like Cargo, they find a source's workspace as the nearest directory at or above it holding `hi.pkg`, resolve its packages offline (local packages from their directories, fetched ones from `hi.lock`'s pins and the workspace's package store, `.hicache/cas`), search the workspace directory as a module-path directory, and reject an import of a package the manifest does not require (`E.PACKAGES`). They never fetch: a package `hibuild` has not vendored is an error telling the user to run `hibuild` in the workspace. The resolution is cached per workspace while the manifests, the lockfile and the local packages' files are unchanged (`crates/hi-build/src/pkgs.rs`). BUILD files load Starlark from packages as repositories: `load("@geom//rules:defs.bzl", "geom_binary")` reads `rules/defs.bzl` of the locked package `geom`, which the loading repository's manifest must require.
* **Cross builds** are ordinary actions with a different `platform`; freestanding firmware images are just another output group.
* **Reproducibility gate:** two builds with different thread counts must produce byte-identical ELF and manifests. CI enforces this on every target; `hic --repro` runs the same check during compilation by rebuilding each source on Rayon thread pools of 1 and 4 threads and comparing artifact hashes.

### 6.3 Modules, interfaces, and separate compilation

A compiled module produces a `.hilib` interface artifact containing:

* normalized declarations (types, effects, grades, multiplicities),
* refinement summaries and law declarations,
* proof certificates (or SMT-LIB inputs for out-of-kernel obligations),
* an e-graph rewrite bundle derived from `@[law]` declarations,
* a cost/stack/allocation summary per exported function,
* a hash of the full compiler+solver configuration.

Interface hashing means an agent adding a proof changes downstream cache keys only if the *summary* changes; proof-body changes that don't alter the certificate are deduplicated by the CAS.

Whole-program compilation is the default: imported declarations are linked into the program's CORE and optimized together. `hic --separate` compiles each imported module to its own object (`--library`) and links them; it gives up cross-module inlining and specialization. The object ABI is the native calling convention over first-order machine values plus the closure ABI (choices.md C22), decided per function from the declaration both sides share:

* a function whose result holds no function value (directly, through a type synonym, or in a constructor field), whose parameters are first-order values or closures whose arguments and result are first-order and whose row native code performs, which is not generic, and whose effects native code performs itself (built-in effects and `@[native]` ones such as `std::io`'s `Io`; erased parameters vanish on both sides) is exported by its library under its qualified name and called through a relocation. A closure argument crosses as the address of the importer's closure ABI entry and the closure itself; the library calls it indirectly under the row its type declares. Its body may build closures and handle effects with the library's handlers: a library's effects are lowered with each exported function as a root, without evidence from a caller, and its CORE carries the export marks through every pass;
* a function returning a closure, taking one that is not first-order or performs an effect its caller handles, or performing such an effect itself, has no single machine-level instance — its closures are defunctionalized against the whole program's closure constructors and its handlers are resolved statically at each call site — so its library exports its checked definition and each importer instantiates it: the closure- and evidence-specialized first-order instances its calls need are compiled into the importer's object, calling the library's exported functions through relocations. Generic functions are instantiated the same way, once per type.

A separately linked program therefore runs the code its whole-program build runs; `crates/hi-compiler/src/separate.rs` and its integration tests check exit status and output against the whole-program build for exactly these cases.

The standard library is ordinary HILANG source in `std/`, embedded in the compiler (`include_dir` in `crates/hi-core/src/stdlib.rs`) and loaded for any `std::…` import (specification.md Appendix B). Library modules are elaborated and kernel-checked once per compiler build: the checked CORE of each is kept in a content-addressed store under the user cache directory (`$XDG_CACHE_HOME/hilang` or `~/.cache/hilang` on Linux), keyed by the compiler binary's build identity, the module path and its source hash, so later compilations decode it instead of elaborating it again. The declarations a program keeps are re-checked with the importing module. No cache stands in for a check (specification §2.5): the kernel replays every theorem's proof and certificates each time it checks a module, and a backend validation claim is re-checked by each process that admits it (one process re-checks one payload once). Within one pipeline the pass framework hashes a module payload once and compares the bytes of later payloads with it, and re-establishes a pass's relation once. Every other module opens `std::prelude` implicitly (`@[no_prelude]` opts out); the prelude is linked lazily, so a module keeps only the library declarations it reaches and a program using nothing from it compiles to the same bytes as before. `crates/hi-core/src/stdlib.rs` indexes the library from the checked sources (modules, content-addressed declarations, laws, certificate counts) for `himath` and the lockfile's law-set hash.

### 6.4 Testing and verification tooling

`hitest` runs five classes of tests, all first-class in the build graph:

1. **Unit/golden** — expected diagnostics, expected IR shapes, expected ELF section layouts.
2. **Property-based** — specifications are already in the types; `hitest` derives generators from refinements and runs QuickCheck-style shrinking with SMT minimization of counterexamples.
3. **Differential** — run the same program through custom semantic backend, LLVM, and reference-interpreter paths; compare observable behavior and contract-level effects. Also cross-target via QEMU for Linux ELF and built-in emulators (`crates/hi-emu`) for freestanding x86-64 and eBPF.
4. **Fuzz** — structured fuzzing of parser, elaborator, solver translation, e-graph rules, and ELF writer; every crash is minimized and added as a golden case.
5. **Cost/regression** — compare grade reports and measured benchmarks with built-in statistical reporting (`crates/hi-verify/src/perf.rs`); fail on statistically significant regressions beyond declared budgets.

Translation validation (§4.5) is itself a test target: the validator is fuzzed with intentionally wrong rewrites and must reject all of them.

### 6.5 Editor integration

**LSP.** Implemented in `crates/hi-lsp` on `lsp-server` and `lsp-types` (LSP 3.18). HILANG-specific additions:

* **Proof-state hover**: show the current obligation, SMT context, proof budget consumed, and which solver discharged it.
* **Inlay hints**: effect row, grade, multiplicity, and inferred refinement at every function call.
* **Code actions**: `synthesize proof`, `strengthen precondition`, `suggest law`, `lower cost bound`, all producing checked edits.
* **Semantic tokens**: proofs, ghost measures, and erased binders rendered distinctly.
* **Incremental sync**: query engine reuses `Parse`/`Elaborate` results per document version; diagnostics arrive as SMT results complete.

**DAP.** Implemented in `crates/hi-dap` using `nix` (`ptrace`) and `gimli`/`object` (DWARF 5 and `.eh_frame`), with a reference-interpreter fallback (`crates/hi-dap/src/interp_backend.rs`) for non-host targets. The adapter maps DWARF ghost entries and manifest metadata to debugger scopes (`Proof`, `EffectRow`, `Grade`, `Region`).

### 6.6 Observability

The compiler emits structured JSON diagnostics and events (`crates/hi-base`, `crates/hi-compiler/src/diag.rs`) for: query hits/misses, solver time per obligation, e-graph node counts and extraction cost, pass declines with reasons, cache hit rates, code size deltas per pass, and grade deltas. CI ingests these into dashboards; agents receive a compact `--explain` report that names the exact annotation responsible for a decision. No telemetry leaves the build without an explicit action output declared in the build file.

---

## 7. Rust 2024 implementation

### 7.1 Repository layout (23 Cargo crates)

```text
Cargo.toml              Rust 2024 edition 23-crate workspace manifest (resolver = "3")
Makefile                build, check, clippy, generate-check, test, verify-manifests, conformance, release
crates/
  hi-base/              shared compiler foundation: lasso interning, compact 4-byte IndexVec IDs, foldhash/hashbrown maps, IrKind/Span/Mult/GradeOp/Module, structured JSON diagnostics
  hi-hash/              BLAKE2b-256 content addressing (blake2b_simd), SHA-256 (sha2), RFC 8949 deterministic canonical CBOR codec
  hi-presburger/        in-process exact Fourier–Motzkin (Farkas over ℚ) and Omega-test integer decision procedure (dashu-int)
  hi-bv/                commutative-ring normal form, abstraction pass, and BDD bit-vector equivalence solver
  hi-solver/            external Z3/cvc5 SMT-LIB2 subprocess bridge
  hi-syntax/            UTF-8/NFC normalization, lexer, Pratt parser, layout resolver, CST, canonical codec, hygienic macro expander, formatter
  hi-kernel/            strictly isolated TCB: CORE AST, CBOR codec, NbE, type/proof/QTT/effect/grade/resource/session/termination checking, certificate replay (zero deps on untrusted crates or std::process)
  hi-vg/                gated-SSA value-graph translation validator (bisimulation, allocation erasure, gamma/choice/loop rules)
  hi-query/             content-addressed memoized query engine with single-flight deduplication, cycle detection, and zstd CAS
  hi-cert/              digest-bound proof, translation-validation (ReflCert), and tensor-algebra certificates
  hi-core/              bidirectional elaborator, Miller unification, module loader, embedded 89-module stdlib, attribute registry, tactics, measure search, certification, comptime, defunctionalization, evidence lowering, CORE mid-end, proof erasure
  hi-mir/               Rayon wave-parallel native semantic SSA/LIR backend: CPU features, CORE→MIR lowering, persistent query spine, cfg-egraph, SCCP, ranges, aegraph, vectorization, MemSSA/SROA, optimal inlining, BDD superopt, tensor e-graph, IRC & PBQP regalloc with Rideau–Leroy validation, reference lowering, compiled MIR/LIR interpreter
  hi-manifest/          artifact manifest extractor, SLSA v1.1 provenance, no-GC/no-RC enforcement, independent certificate-chain verifier
  hi-encode/            Rayon-parallel ISA encoders (x86-64, AArch64, RISC-V 64, Wasm32/Wasm64/wasi-threads, eBPF), independent decoders (iced-x86, disarm64, riscv-decode, wasmparser, RFC 9669 eBPF), machine-code & LLVM object lifters, DWARF 5 location/inline/CFI builders, symbolic disassembly
  hi-codegen/           deterministic ELF64/Wasm/eBPF/firmware writer, mold-style static ELF64 linker, C startup (crt), DWARF 5, .eh_frame, freestanding runtime, textual LLVM IR emitter
  hi-domains/           529-pass inventory (passes.json, spec.rs), topological dependency registry, Rayon-parallel mid-end pipeline, DomainView/DFG, SAT solver, 53 domain tables across 8 modules, 44 --emit domain artifact emitters
  hi-emu/               freestanding x86-64 emulator (iced-x86), BTF/BTF.ext validator, RFC 9669 eBPF verifier (Tnum + intervals) and VM
  hi-build/             Starlark planner (starlark), action graph, CAS, hi.pkg MVS/vendoring/hi.lock, Linux namespace+seccomp sandbox (nix), persistent workers, REAPI v2 gRPC (tonic/prost/tokio), HTTPS CAS/archive transport (ureq + rustls), release bundler
  hi-compiler/          compilation driver, pass orchestration, separate compilation, Z3/cvc5 cross-checking, CORE lints (hilint), doc generator (hidoc), incremental REPL (hirepl)
  hi-lsp/               LSP 3.18 language server (hils: hover, definitions, references, rename, inlay hints, proof states, semantic tokens)
  hi-dap/               Debug Adapter Protocol adapter (hidap: native ptrace + DWARF 5 + interpreter fallback + manifest scopes)
  hi-verify/            hitest suites (16 modes + 48 domain suites), perf/A-B gates, conformance audit, strict Cargo/Cargo.lock/source TCB isolation audit
  hi-cli/               unified multicall `hilang` binary (mimalloc global allocator) dispatching all 54 tools (10 core + 44 domain) via argv[0] symlinks in dist/bin/
std/                    89 embedded HILANG standard library modules (*.hi)
benchmarks/             matched HILANG, C, and Rust benchmark kernels
testdata/               golden corpora, kernel accept/reject corpora, cross-target fixtures
```

### 7.2 Workspace dependencies (`Cargo.toml`)

Per `docs/spec/choices.md` C4, the compiler builds in pure Rust 2024 (`make build` / `cargo build --release --bin hilang`) with zero solver or LLVM FFI bindings. External native tools (`z3`, `cvc5`, `llc`/`ld.lld`) are invoked out-of-process over SMT-LIB2 or LLVM IR. Key workspace dependencies in `Cargo.toml`:

| Need | Crate(s) | Notes |
|---|---|---|
| Core structures & parallelism | `rayon`, `dashmap`, `hashbrown`, `foldhash`, `index_vec`, `lasso`, `smallvec`, `fixedbitset`, `bitflags`, `parking_lot`, `mimalloc` | Rayon wave-parallelism, concurrent interning, niche-optimized IDs, mimalloc allocator |
| Build DSL | `starlark` | Deterministic Starlark evaluator for `BUILD.hi` and `hi.pkg` files |
| Hashing & compression | `blake2b_simd`, `sha2`, `zstd`, `flate2`, `serde`, `serde_json`, `hex` | BLAKE2b-256 CAS keys, SHA-256 REAPI digests, zstd blob compression |
| Disassembly / binary formats | `iced-x86`, `disarm64`, `riscv-decode`, `wasm-encoder`, `wasmparser`, `object`, `gimli` | Independent ISA decoding/validation, Wasm, ELF64, DWARF 5 |
| Remote execution & HTTPS | `tonic`, `prost`, `tokio`, `ureq` (`rustls`), `http` | Bazel REAPI v2 gRPC client/server and rustls HTTPS CAS/package transport |
| OS / sandboxing | `nix`, `libc` | Linux namespaces, seccomp, ptrace |
| Editor protocols & stdlib | `lsp-server`, `lsp-types`, `include_dir`, `thiserror`, `dashu-int`, `unicode-normalization` | LSP 3.18, embedded stdlib, arbitrary-precision Presburger arithmetic, Unicode NFC |
| Testing | `proptest` | Property-based soundness testing |

In-process core infrastructure (Pratt parser, canonical CBOR, Fourier–Motzkin/Omega Presburger prover, BDD bit-vector prover, e-graph engine, value-graph translation validator, ELF/Wasm/eBPF writers, x86-64 freestanding emulator, eBPF verifier/VM, and CLI framework) is implemented directly in the workspace crates.

### 7.3 Host compiler engineering

* **Compact handles and interning.** Core terms, blocks, and symbols use compact 4-byte niche-optimized `IndexVec` handles and concurrent `lasso` string interning (`crates/hi-base`). No map iteration order affects output.
* **Host memory behavior.** The Rust 2024 host compiler uses deterministic ownership and `mimalloc` (`crates/hi-cli/src/main.rs`) with zero GC; emitted binaries likewise contain zero GC or RC (axiom A13).
* **Parallelism.** Compilation runs with Rayon wave-parallelism across independent call-graph SCCs (`crates/hi-mir`), ISA function encoding (`crates/hi-encode`), read-only domain passes (`crates/hi-domains`), and test suites (`crates/hi-verify`); linking (`crates/hi-codegen/src/link.rs`) produces deterministic hash-sorted output.
* **Solver economics.** Obligations are simplified and shared before SMT; refinement subtyping uses cached summaries; repeated identical queries hit the `hi-query` CAS keyed by canonical CBOR digests. Both solvers run in release mode when installed; their results are compared and recorded.
* **Canonical host compiler.** Self-hosting (`hiboot` / `hi1`) is intentionally excluded from scope; the Rust 2024 23-crate workspace is the canonical compiler implementation.

### 7.4 Release artifacts

Every release ships: the `hi*` binaries for the host, pinned solver/LLVM hashes, three target sysroots (Linux x86_64/aarch64/riscv64), freestanding startup/linker-scripts for all three ISAs, the standard law library, and a reproducibility report. No dynamic dependency on system libraries except the pinned LLVM/Z3/cvc5 shared objects, which are themselves hashed and shipped.

---

## 8. Verification and quality gates

### 8.1 Test pyramid

| Level | What it checks | Gate |
|---|---|---|
| Kernel | Core typechecking, proof-term checking | Every Core term rejected/accepted as expected |
| Frontend | Lex/parse/elaborate diagnostics, solver translation | Golden corpus, fuzz seeds |
| Semantic | Refinement, effects, grades, linearity, sessions, termination, flow | Counterexample models must be reproducible |
| Optimizer | E-graph rewrites, superopt candidates, translation validation | Wrong rewrite must be rejected |
| Backend | Instruction selection, relocations, ELF layout, freestanding images | Byte-level golden for headers; behavioral for code |
| End-to-end | Full programs on all six targets | Differential execution plus manifests |

### 8.2 Translation validation and certificate checks

Each function carries a `ReflCert` chain: `CORE -> EFF -> GRD -> MIR -> LIR -> MCU`. A certificate is a sequence of equivalence/refinement claims, each discharged by SMT under the function's precondition. The verifier (`himanifest verify`) re-runs the kernel check on certificates and re-hashes inputs; a binary without a valid chain cannot be marked release.

### 8.3 Differential execution

* Linux ELF: native on x86_64; QEMU user-mode on aarch64/riscv64.
* Freestanding: instruction-set simulators with MMIO models derived from `device` declarations; tests assert on written device registers, not printed text.
* All three codegen paths are compared on the same corpus with the same manifest; differences in observable effects are failures.

### 8.4 Performance and cost gates

* Static: grade reports must be within declared bounds (`c ≤ …`, `stack ≤ …`, `allocation ≤ …`).
* Dynamic: benchmark suites run with `benchstat`; regressions beyond budgets fail CI.
* Size: each specialization has an I-cache budget; linker emits a size report per function and per target.

### 8.5 Reproducibility

No timestamps, no hostnames, no thread-order dependence, no unpinned tools. The target CPU is an explicit input: `native` is resolved to its feature list before anything is hashed, so two hosts with the same features produce the same artifact and the manifest says which machine an artifact is for. CI builds with an explicit `--target-cpu` twice on different machines and different `-p` values and requires equality.

---

## 9. Delivery phases

| Phase | Deliverable | Exit criterion |
|---|---|---|
| P0 | Repo skeleton, hash/CAS/query engine, lexer, Pratt parser, CST, `hifmt` | Golden parser corpus passes; two builds hash-identical |
| P1 | Core AST, universes, kernel, bidirectional elaboration, unification | Kernel accepts/rejects term corpus correctly |
| P2 | Refinement logic, Z3+cvc5 clients, certificates, proof budgets | Obligation corpus solved by both solvers with matching models |
| P3 | QTT multiplicities, linearity, ownership, region/borrow checks | Move/leak/double-use diagnostics golden-tested |
| P4 | Effect rows, handlers, evidence translation, answer refinement | Handler suite compiles; effect inference golden-tested |
| P5 | Grades, cost/stack/allocation inference, WCET reports | Grade solver matches hand-computed bounds |
| P6 | Sessions, capabilities, flow, constant-time, law checker | Protocol/security corpus passes |
| P7 | MIR, monomorphization, specialization, proof-driven rewrites, BCE | Optimizer validation certificates pass |
| P8 | E-graph, superoptimizer, branch/cost decisions, all §4.4 passes | Each pass has A/B evidence and validation |
| P9 | Direct ELF emitter + linker + DWARF + direct emitter path | Bootloader-free Linux ELF runs on x86_64 |
| P10 | LLVM path + lld + cross targets (aarch64, riscv64) | Differential execution on all Linux targets |
| P11 | Freestanding startup, devices, vectors, images | Firmware tests pass on all three ISAs |
| P12 | `hibuild`, CAS/REAPI, workers, sandbox, lockfiles, reproducible CI | Hermetic distributed build with remote cache hits |
| P13 | `hils`, `hidap`, `hitest`, `hidoc`, `hirepl`, `himanifest` | Editor can display proof state and ghost variables end-to-end |
| P14 | Full verification gate, performance gates, reliability grades (self-hosting excluded by scope) | Release manifests validate; conformance audit passes |

Phases are ordered by dependency, not by calendar. Every phase lands with all checks for its surface enabled; no phase ships a stub.

---

## 10. Risks and mitigations

| Risk | Why it is real | Mitigation |
|---|---|---|
| SMT unsoundness or divergence | Solvers have bugs and may hang | Two independent solvers, certificates, kernel recheck, strict budgets, no solver in release without agreement |
| Proof-term blowup | Dependent proofs can be enormous | SMT certificates instead of explicit proof terms; hash-consing; proof erasure before MIR |
| E-graph explosion | Equality saturation can blow memory | Saturation limits guided by grades, guided saturation, deterministic extraction, hard node budgets with diagnostics |
| Specialization code bloat | Per-call-site versions multiply | I-cache grade budget, outline cold paths, merge equivalent specializations by hash |
| Missing LLVM version on host | Bindings support 15–23, not arbitrary LLVM | Pin the LLVM hash in CAS; direct emitter path remains fully functional without LLVM |
| External SMT solver subprocesses | Z3 and cvc5 are external binaries with differing versions and flags | Out-of-process SMT-LIB2 invocation (`crates/hi-solver/src/process.rs`), deterministic 5s timeouts, dual-solver cross-checking, kernel certificate replay |
| Freestanding ABI mistakes | No libc to blame; vector tables and relocations are unforgiving | Device capabilities, golden header tests, simulator-based differential tests, no unpinned assembly |
| Build cache poisoning | A wrong cached artifact silently spreads | Content hashes include tool/solver/flag versions; validation certificates stored with results; reproducible-build gate |
| Agent-generated over-specification | Agents may write contradictory annotations | Contradiction is a compile error with a model; `--explain` names the pair of facts in conflict |
| Host compiler speed | Heavy analysis slows iteration | Query cache, persistent workers, solver result caching, parallel obligations, separate `hirepl` fast path |

---

## Appendix A — Worked example: body and caller

The signature is in §3.4. The body uses only checked facts; every proof is erased before MIR.

```text
  = let c ← get<Counter>                    -- state<Counter> effect
    put<Counter> (c + 1)
    if hi ≤ lo then throw Miss              -- exn<Miss> effect; cold path
    let mid : Nat := lo + (hi - lo) / 2     -- overflow-free by refinement
    have hlo : lo ≤ mid := by omega
    have hhi : mid ≤ hi := by omega
    case compare (index xs ⟨mid, by omega⟩) key of
      EQ => pure (F ⟨mid, by omega⟩ refl, xs, sess)
      LT => if mid = hi then throw Miss
            let (r, xs', sess') ← binarySearch xs key (mid+1) hi sorted ord dev sess
            pure (r, xs', sess')
      GT => if mid = lo then throw Miss
            let (r, xs', sess') ← binarySearch xs key lo (mid-1) sorted ord dev sess
            pure (r, xs', sess')
  where
    lemma midpoint_lt (h : lo < hi) : lo + (hi-lo)/2 < hi := by omega
```

Caller with handlers chosen explicitly; the open row `e` is instantiated by the handler set, and the optimized code contains no dictionary, no exception table, and no counter stores beyond the net increment:

```text
let (r, xs', s') =
  with state(0) <| with exn <| binarySearch xs key 0 (n-1) sorted ord dev sess
in match r with
   | F i p => use (index xs i)   -- compiler rewrites this to `key` using p
   | Miss  => ...                -- sentinel n, no tag word
```

## Appendix B — Effect row grammar

```text
Row    ::= '{' Label (',' Label)* ('|' RowVar)? '}'
Label  ::= LabelName ('<' Type (',' Type)* '>')?
LabelName ::= IDENT | 'io' | 'div' | 'exn' | 'alloc' | 'state' | 'net' | 'atom'
RowVar ::= ρ | ∅
```

Subeffecting is row inclusion; handler types consume a label and may replace it with a different row. Grade composition follows the row structure: `grade(ε ∪ δ) = grade(ε) + grade(δ)`.

## Appendix C — Grade algebra

```text
G = { 0, 1, ω } ∪ Nat ∪ { (a,b) : a,b ∈ G } with:
  sequential: g₁ · g₂              -- multiply/add costs along a path
  branch:     g₁ + g₂ = max(g₁,g₂) -- worst case; profile weights give expected case
  zero:       0                    -- no cost
  one:        1                    -- one unit of the measured resource
```

Instances: `Cost` (comparisons/instructions), `Stack` (frames), `Alloc` (bytes), `Secret` (flow lattice), `Time` (WCET), `Size` (code bytes). The pass manager extracts the minimum-cost e-graph representative using a weighted sum over these instances; a specialization that violates any declared upper bound is rejected before instruction selection.

## Appendix D — Build file example

```python
# BUILD.hi — Starlark subset evaluated by hibuild
load("@std//rules:hi.bzl", "hi_binary", "hi_library", "hi_firmware")

hi_library(
    name = "search",
    srcs = ["search.hi", "vect.hi", "laws.hi"],
    solver = "both",
    fuel = 5000,
    laws = ["@std//laws:ordering"],
)

hi_binary(
    name = "tool",
    deps = [":search"],
    target = "x86_64-unknown-linux-gnu",
    opt = 4,
    pie = True,
    budgets = {"cost": "auto", "stack": "declared", "size": "64KiB"},
)

hi_firmware(
    name = "sensor",
    srcs = ["sensor.hi", "devices.hi"],
    target = "riscv64-unknown-none-elf",
    memory = "memory.ld",
    image = "bin",
)
```

## Appendix E — CLI transcript (agent-facing)

```text
$ hic --target aarch64-unknown-linux-gnu --opt=4 --solver=both \
      --explain --manifest search.hi -o search

  checked  41 obligations (z3:41 cvc5:41, agreement:41)
  erased   18 proofs, 0 runtime bytes
  effects  state<Counter>, exn<Miss> (handlers: static)
  grades   cost ≤ 4, stack ≤ 3, alloc = 0, WCET ≤ 312 cycles
  passes   proof-rewrite: 3 rewrites; bce: 6 checks removed;
           alias-eliminate: 1; effect-fuse: counter → 1 register add;
           branch-shape: cmov; sentinel-repr: Miss = n
  validated 12/12 certificates; translation validation OK
  emitted  ELF ET_DYN, 8.2 KiB, build-id 9f2c…, manifest .note.hilang.manifest
```

## Appendix F — Glossary

| Term | Meaning |
|---|---|
| QTT | Quantitative Type Theory; multiplicities `0`/`1`/`ω` on binders |
| Row | Open set of effect labels, polymorphically extensible |
| Evidence | Dictionary representing an effect row at runtime; eliminated when handlers are known |
| Grade | Semiring-annotated resource use; also an optimizer objective |
| Measure | Total ghost function used in refinements |
| Certificate | Machine-checkable evidence that an obligation or rewrite is valid |
| Session endpoint | Linear channel whose type is the remaining protocol state |
| Capability | Unforgeable token granting access to a device or privileged operation |
| CAS | Content-addressable store: `hash -> bytes` |
| Action | Hermetic pure build step keyed by hashes of inputs, tools, env, platform |


## 11. 2026 state-of-the-art addendum

This section records a second research pass (November 2026). It does not replace anything above; it amends specific mechanisms with results published after the core design was written. Every amendment below is normative for the final compiler.

### 11.1 New type-theory results adopted

| Result | Source | Amendment to HILANG |
|---|---|---|
| Unified view of the two dominant graded-type traditions | [Same Coeffect, Different Base (ICFP 2026)](https://icfp26.sigplan.org/details/icfp-2026-icfp-papers/25/Same-Coeffect-Different-Base-Connecting-Two-Dominant-Approaches-to-Graded-Types), [extended version](https://arxiv.org/abs/2606.28042) | §3.2/§C: replace two separate grade encodings (coeffect annotations vs graded modal arrows) with one `Grade<Base>` structure with two views and a proven translation. `GRD` IR stores both views; the pass manager reads whichever is cheaper to evaluate. |
| Impredicativity in linear dependent type theory | [Speight & van der Weide 2026](https://arxiv.org/html/2602.08846v1), [TYPES 2026 abstracts](https://types2026.cse.chalmers.se/files/book-of-abstracts.pdf) | §3.2: keep impredicative `Prop` and strictly proof-irrelevant `SProp`; restrict elimination from linear `Prop` to singleton/proof-irrelevant cases. This makes erased proofs safe in the presence of impredicativity. |
| Typestate via revocable capabilities | [PLDI 2026, DOI 10.1145/3808323](https://arxiv.org/html/2510.08889v2) | §3.8/§B: extend `cap<Resource, R|W|X, role>` with a linear `revoke` operation and a dynamic authority state. Session endpoints and MMIO capabilities can now be temporarily granted and revoked, with the state tracked in the type. |
| Algebraic reconstruction of types and effects | [Remarks on Algebraic Reconstruction of Types and Effects (2026)](https://arxiv.org/html/2601.15455v1) | F9: implement effect-row inference as algebraic reconstruction with the paper's completeness theorem as the acceptance criterion, instead of ad-hoc row unification with heuristics. |
| Dependent effect systems with refinement and grading | [Category-theoretic framework for dependent effect systems (2026)](https://arxiv.org/html/2601.14846v1) | §3.5: effect rows may mention term-level refinements and grades in their labels; `exn<E(v)>` is now legal and the row solver handles dependent labels. |

### 11.2 Compiler: e-graphs become persistent infrastructure

The biggest shift in 2026 compiler research is that equality saturation is no longer a local pass — it is a persistent, versioned compiler abstraction.

| Result | Source | Amendment |
|---|---|---|
| Persistent e-graphs / Tamagoyaki | [E-Graphs as a Persistent Compiler Abstraction (2026)](https://arxiv.org/abs/2602.16707v2), [MLIR workshop 2026 slides](https://www.llvm.org/devmtg/2026-04/slides/mlir/mlir_merckx.pdf) | §4.1: add query `EGraph(moduleHash, lawSetHash, targetHash) -> EGraphHash`. The saturated e-graph is stored in the CAS and reused across functions, builds, and machines. It is not rebuilt per invocation. |
| Versioned e-graphs | [Versioned E-Graphs (PLDI 2026)](https://dl.acm.org/doi/10.1145/3808249) | §4.5: saturation is incremental across query versions; only invalidated e-classes are re-saturated. This is the missing link between the query engine and the optimizer. |
| Equality saturation over control-flow graphs | [E-Path (2026)](https://arxiv.org/html/2605.28694) | §4.4: add pass `cfg-egraph`, which saturates CFG structure (loop rotation, branch merging, join-point deduplication) in addition to expression trees. Effect rows constrain which CFG rewrites are legal. |
| Strategy/rewrite synthesis | [LLM-Guided Strategy Synthesis for Scalable Equality Saturation (2026)](https://arxiv.org/html/2604.17364v1) | §6.4: agents may synthesize rewrite *strategies*, but output is treated as untrusted. Every generated rule must be proven by SMT or the kernel before entering the law set; strategies are stored as verified bundles in the CAS. |
| Global code-size-optimal inlining | [A New Approach to Optimal Function Inlining for Code Size Minimization via E-graphs (2026)](https://pure.au.dk/portal/en/publications/a-new-approach-to-optimal-function-inlining-for-code-size-minimiz) | §4.4: replace `inline-budget` heuristics with global e-graph extraction over the whole call graph, using the `Size` grade as objective. This can remove functions entirely, not just shrink call sites. |
| Tensor/domain superoptimization | [Unleashing Equality Saturation for Tensor Program Superoptimization (2026)](https://arxiv.org/html/2609.12330v1) | §4.4: extend `simd-synth` with tensor dialect rules; the `Vect n` index and shape refinements provide the same static information the tensor compilers exploit. |

New query spine entries:

```text
EGraph(moduleHash, lawSetHash, targetHash) -> EGraphHash
Saturate(EGraphHash, version, budget) -> SaturatedHash + Cert
Extract(SaturatedHash, CostFunctionHash) -> backend.Function
CFGEquality(MirHash, effectRowHash) -> MirHash' + Cert
```

### 11.3 Agent-first language research validates and sharpens HILANG

The premise "languages designed for AI agents to write" is now an active field: [agentlanguages.dev](https://agentlanguages.dev/) tracked 42 projects as of October 2026, grouped into syntactic, verification, and runtime-contract camps. HILANG deliberately spans all three: maximal explicit syntax (§3), machine-checked contracts (§3.6), and runtime contract effects (added below). Representative recent work:

| Result | Source | Amendment |
|---|---|---|
| Agent reliability as a language agenda | [Agents as Software: A Programming Languages Agenda for Agent Reliability (Onward! 2026)](https://arxiv.org/html/2609.32198v1) | §7/§8: add a `Reliability` grade instance (retry bounds, timeout bounds, partial-failure budgets). It is checked like cost and appears in manifests. |
| Failure-compiled contracts for long-horizon agents | [Contract Before Code (REALM 2026)](https://aclanthology.org/2026.realm-1.72.pdf) | Contracts are written before the implementation and checked against it independently of its internal code. HILANG discharges `requires`/`ensures` statically (the kernel proves them at every call and body), which subsumes executable monitors: a statically proved contract cannot fail at run time, so no monitor is emitted. |
| Runtime contracts for coding agents | [Beyond Prompts: Runtime Contracts for Coding Agents (Nov 2026)](https://arxiv.org/html/2611.19549v1) | §B: add effect label `contract<Spec>` with defined on-violation behavior (trap, degrade, or escalate). It is a declared effect, not an implicit assertion. |
| Agent-native and agent-only language designs | [MAGE (2026)](https://nervosys.ai/blog/announcing-mage), [Agent-Native by Design (Nov 2026)](https://arxiv.org/abs/2611.21298), [Vercel Zero discussion (2026)](https://www.alexcloudstar.com/blog/vercel-zero-language-ai-agents-2026) | Confirms A1: no legacy syntax, no human ergonomics constraint, structured diagnostics as the primary interface. HILANG's `--explain` output is a first-class API, not a nicety. |

### 11.4 Build systems in 2026

* [Buck2 remote execution](https://buck2.build/docs/users/remote_execution) confirms REAPI compatibility as the de facto interoperability layer; our §6.2 remote executor targets the same API.
* [Namespace's Bazel Remote Execution launch (Aug 2026)](https://namespace.so/blog/bazel-remote-execution) demonstrates multi-platform remote execution as a commodity service; our remote scheduler should treat Linux x86_64/aarch64/riscv64 workers as interchangeable action executors.
* [One store, two frontends (Oct 2026)](https://fzakaria.com/2026/10/17/one-store-two-frontends) argues for relocatable binaries over a shared store. Amendment to §6.2/§7.4: CAS blobs are content-addressed and relocatable; `hibuild` can materialize the same store into a project-local directory, a shared daemon store, or a remote mount without changing action hashes. Frontend (Starlark) and backend (executor) remain separate processes.

### 11.5 Consolidated amendments

| Earlier section | Amendment |
|---|---|
| §3.2 | Single `Grade<Base>` with two views; linear-Prop elimination restriction |
| §3.5 | Dependent effect-row labels |
| §3.8 / §B | Revocable capabilities; `contract<Spec>` effect |
| §4.1 | Persistent e-graph query + versioned saturation |
| §4.4 | `cfg-egraph`, global e-graph inlining, tensor rules |
| §6.4 | Verified strategy synthesis; failure-compiled contract command |
| §7.2 | `Reliability` grade in manifests |
| §6.2 / §7.4 | Relocatable CAS store, REAPI multi-platform workers |
| §C | Unified coefficient/graded-modal grade algebra |

These amendments are included in the phase exits: P6 adds revocable capabilities and contract effects, P8 adds persistent/versioned e-graphs and CFG saturation, P12 adds the relocatable store, and P14 requires reliability grades in the release manifest.


## 12. Requirement coverage audit

This matrix maps each core design requirement to its normative section in this document.

| Requirement | Where it is specified |
|---|---|
| Completely from-scratch full-stack compiler | §0, §4 (query engine, multi-level IR, 529-pass inventory, custom semantic backend + LLVM path), §7 (Rust 2024 implementation) |
| Toolchain | §6.1: 10 core tools (`hic`, `hibuild`, `hitest`, `hils`, `hidap`, `hifmt`, `hilint`, `hidoc`, `hirepl`, `himanifest`), plus 44 specialized tools = 54 tools dispatched by `hilang` (`hiboot` excluded by scope) |
| Build system | §6.2: Starlark planner, hermetic actions, CAS + action cache, REAPI v2 remote execution, `ureq` + `rustls` HTTPS transport, persistent workers, Linux sandboxing, relocatable store |
| Language & type theory | §3 (dependent types, QTT, refinements, effect rows, grades, sessions, capabilities, flow, constant-time, laws, macros), §11 (2026 extensions) |
| Agent-first explicitness | Axiom A1, §3.1–§3.4, §6.5, §11.3 |
| Rust 2024 23-crate host compiler | §7.1 workspace layout, §7.2 pinned `Cargo.toml` dependencies, §7.3 host engineering, `docs/spec/choices.md` C4 |
| No backwards compatibility or legacy support | Compatibility policy at top of document; Axiom A1; no shims, no deprecation paths, no dual code paths |
| Linux ELF and freestanding bare-metal targets | §5.1–§5.3 target matrix, static PIE ELF emission, freestanding `_start`, device capabilities, interrupt vectors, firmware image emission |
| Full pass inventory & verification | §4.3 (20 frontend passes), §4.4 and §§13–52 (509 mid-end/domain/backend passes), §11.2 (2026 optimizer upgrades); Axiom A13 forbids GC and RC in emitted programs |
| Research addenda | §2.1 (47-source foundation table), §§11–52 covering 2026 type/compiler/agent results and 40 specialized verification/compilation domains with inline citations throughout |


### 12.1 "Nothing deferred" check

| Capability category | Count / location |
|---|---|
| Design axioms | 15 (§1, A1–A15 including A13 no GC/RC, A14 exact machine, A15 binary over compiler) |
| Research sources in foundation table | 47 cited links across 16 rows (§2.1), plus 20+ new sources in each of §11 and §13–§52 |
| Frontend passes | 20 (§4.3) |
| Mid-end passes | 509 (44 + 21 + 11 + 12 + 13 + 11 + 12×14 + 16 + 19 + 16 + 16 + 16 + 8 + 16 + 10 + 8×5 + 9×8 across §4.4 and §13–§52), plus `cfg-egraph`, global e-graph inlining, tensor rules, persistent/versioned e-graphs from §11.2, and natural-loop LICM |
| Backends | 2 (§4.6): custom semantic backend (`crates/hi-mir`, `crates/hi-encode`, `crates/hi-codegen`, default) and selectable LLVM IR path (`--backend=llvm`) |
| Target triples | 10 (§5.1's six Linux/freestanding plus `wasm32-wasi`, `wasm32-wasi-threads`, `wasm64-wasi`, `bpfel-unknown-none` in §20.2; target classes `gpu`, `npu`, `distributed`, `hw` in §17 and `unikernel` in §24) |
| CLI tools | 54 (10 core tools in §6.1 plus 44 domain tools: `hicomponent`, `higrad`, `hisem`, `hizk`, `hisync`, `himon`, `hiprov`, `himodel`, `hisecure`, `hinet`, `hipim`, `hicert`, `hiagent`, `hirepo`, `hideploy`, `hiproof`, `himath`, `hifed`, `hiftqc`, `hionline`, `hilineage`, `hicodec`, `hipersistent`, `hitee`, `hishader`, `hiquant`, `hiparallel`, `hiwasmfx`, `hirt`, `hirate`, `hiprob`, `hicgra`, `hineuro`, `hiams`, `hidqc`, `hiproto`, `hifair`, `hiagentsec`, `hitx`, `hisynth`, `hishift`, `hidistributed`, `hiparse`, and `hihls` in §14–§52; dispatched via `hilang` + symlinks in `dist/bin/`; `hiboot` excluded by scope) |
| Delivery phases | 15 (§9), each with an exit criterion |
| Appendices | 6 (§A–§F), plus this audit and the 2026 addendum |

Every one of the 529 registered passes but two has a dedicated implementation (`hi_domains::implementation_for`); `rdma-lower` and `nic-offload` decline on every supported target, for the reasons `docs/reference/pass-classification.md` records. The 20 frontend passes are the frontend itself: lexing, layout and parsing in `crates/hi-syntax/src/lexer.rs` and `parser.rs`, hygienic macro expansion (`crates/hi-syntax/src/expand.rs`), hash-pinned imports (`crates/hi-core/src/modules.rs`), elaboration with implicit arguments by Miller pattern unification (`crates/hi-core/src/elaborator.rs`, `unify.rs`), certified refinement checking (`crates/hi-core/src/formula_elab.rs`), enforced effect rows with row polymorphism and grades (`crates/hi-kernel/src/effects.rs`), QTT and capabilities (`crates/hi-kernel/src/qtt.rs`), sessions, termination by ranking functions and size change, laws and representation hints (`crates/hi-kernel/src/data_term.rs`), information flow and match coverage (`crates/hi-kernel/src/typecheck.rs`), the kernel re-check (`crates/hi-kernel/src/lib.rs`) and the interface seal (`crates/hi-core/src/lowering.rs`). The §4.4 mid-end runs in the CORE mid-end (`crates/hi-core/src/midend.rs`) and the native backend (`crates/hi-mir`, `crates/hi-encode`, `crates/hi-codegen`): bounds-check elimination, in-place updates, last-use release, contract specialization and multi-versioning, effect fusion, capability stripping, arena regions, alias-aware memory forwarding, word representations of data (unbox, sentinel, tag-minimize, packed), SIMD vectorization with BDD-verified lane synthesis, exception joins, system-call output, fences, session channels and the constant-time, flow, allocation, cost, WCET and size checks (`docs/architecture/backend.md`). The domain passes of §13–§52 are dedicated domain implementations across 53 tables in `crates/hi-domains/src/domains/` over a typed view of the program (`DomainView` in `crates/hi-domains/src/view.rs`: the declarations, and per declaration the performed operations of the pass's effects with their arguments evaluated to literals and constructor trees) and over the data-flow graphs of total functions (`crates/hi-domains/src/dfg.rs`). The registry records each pass's class: a transform adds or rewrites CORE that the kernel re-admits (every domain transform runs before the CORE mid-end, which optimizes the generated code like the program's own), a check rejects the program at the offending source span, an artifact pass lowers to an artifact `--emit` can write after validating it, and a report pass writes the manifest's `domain_reports` (79 transforms, 242 checks, 41 artifact passes and 90 reports). The registry certifies every entry in document order.

Every item requested is present with a mechanism, a trust model, and a verification gate. There are no stubs, no "future work" sections, and no compatibility modes.


## 13. Maximum performance, maximum facts, memory efficiency

This section adds capabilities that directly target binary speed, memory efficiency, and correctness, and explains how the compiler exploits the facts the language carries.

### 13.1 The central insight: our refinements are already a polyhedral model

The polyhedral model represents loop iterations as integer points in Presburger polyhedra and derives legal transformations from dependence analysis ([survey of general-purpose polyhedral compilers, ACM TACO 2024](https://dl.acm.org/doi/full/10.1145/3674735), [Polly](https://polly.llvm.org/), [Polygeist](https://papers.wsmoses.com/Polygeist_PACT.pdf), [PolyMorphous (IPDPS 2025)](https://www.computer.org/csdl/proceedings-article/ipdps/2025/323700a383/28Ai93wcjOo), [MLIR Linalg dialect rationale](https://mlir.llvm.org/docs/Rationale/RationaleLinalgDialect)). HILANG's refinement logic is Presburger arithmetic over naturals/integers with arrays. That means **every affine loop whose index bounds are written as refinements already carries a polyhedral program** — no inference needed.

New IR dialect `POLY` between `GRD` and `MIR`:

```text
poly.loop  { domain: { i | 0 ≤ i ∧ i < n }, schedule: θ(i) = (i, 0),
             write: A[i], read: A[i-1], effect: {}, grade: c ≤ n }
poly.tile   (i, j) by (32, 32)   -- legality discharged by SMT dependence proof
poly.fuse   L1 L2                -- only if effect rows commute
```

Passes:

| Pass | Consumes | Transformation |
|---|---|---|
| `poly-lift` | refinement bounds on loop indices, absence of `io`/`atom` | Lifts affine loops into `POLY`; non-affine loops stay in MIR |
| `poly-schedule` | dependence polyhedra + effect commutativity | Tile/fuse/interchange/skew with SMT proof of legality; learns schedules in the style of [LOOPer (PACT 2025)](https://www.computer.org/csdl/proceedings-article/pact/2025/829500a201/2cuFztUF5kY) |
| `poly-extract` | extracted schedule | Lowers to MIR loops with provably safe vectorization and no scalar tail where bounds align |

This is a decisive advantage over C: C compilers must *discover* affine structure from binary code; in HILANG the agent writes it as a refinement and the compiler verifies it.

In HILANG a loop is a total recursive function over one array whose index counts up to an affine bound, its step an inner loop or one `array_set` whose subscript and `array_get` reads are affine; `@[poly]` marks the outermost function of a nest, and `@[poly(interchange)]`, `@[poly(skew)]` or `@[poly(tile, b)]` request a schedule. The refinements and preconditions of that function's parameters are the nest's context. `poly-lift` rejects a marked function that is not an affine nest at the offending bound or subscript; `poly-schedule` decides each schedule for every parameter value the context allows (Omega test) and rejects a requested one at the access whose dependence it reverses, otherwise choosing interchange when it shortens the innermost stride; `poly-extract` adds the scheduled loop functions to CORE — each takes its bound as a parameter, so the kernel proves its termination — and makes the outermost function enter them.

### 13.2 Memory management: deterministic reclamation only — no GC, no RC

HILANG has no tracing collector, no reference counting, and no implicit reclamation of any kind. Every allocated value is owned by exactly one linear token or lives in a named region with an explicit reset point. There is no cycle collector: a cyclic structure must be expressed as a linear/region-owned graph with a proved break point, or it is rejected at elaboration. By axiom A13 there is no collector, no refcount field, no write barrier, no finalizer, and no safepoint in any emitted binary.

| Mechanism | Source | HILANG integration |
|---|---|---|
| Linear ownership and last-use drop | §1 A5/A13; RustBelt-style ownership model (§16.1) | A `1` token has exactly one last use; the compiler inserts the single deallocation there. No refcount increments or decrements exist. |
| Region/arena reset | `alloc<Region>` in §3.5 | Whole-region free at the region's linear lifetime end; no per-object finalizers and no remembered sets. |
| In-place reuse | [FP2 overview](https://www.microsoft.com/en-us/research/blog/fp2-fully-in-place-functional-programming-provides-memory-reuse-for-pure-functional-programs), [Linearity and Uniqueness: An Entente Cordiale](https://doi.org/10.1007/978-3-030-99336-8_13) | When a unique input (linear, and with no other reference) is consumed, release and reuse are proven from types and the kernel's uniqueness facts; `free` followed by `alloc` of the same shape becomes one in-place write. |
| Stack allocation | `stack ≤ k` grade (§3.4) | Short-lived values live in stack frames; no heap metadata, no allocation on the hot path. |
| Explicit free | `alloc<Region>` effect | `free` is a visible linear operation with a proof obligation; nothing is reclaimed implicitly. |

New passes:

| Pass | Consumes | Transformation |
|---|---|---|
| `linear-drop-insert` | last-use analysis on unique `1` tokens | Inserts the deterministic deallocation at each last use of a unique value |
| `region-reset-place` | region lifetimes | Places one reset per region; proves no live reference survives it |
| `fp2-inplace` | unique linear consumption + purity | Converts functional updates of unique values to in-place writes with observational-equivalence proofs |
| `footprint-grade` | stack + region grades | Adds `Footprint ≤ bytes` to the manifest and rejects programs exceeding it |

Automatic reclamation (reference counting, tracing collection) is not part of the language.

### 13.3 Data layout as a first-class, profiled, provable choice

Data layout research ([cache-conscious structure layout, PLDI 1999](https://ftp.cs.wisc.edu/wwt/pldi99_cache_layout.pdf), [cache-conscious data placement, ASPLOS 1998](http://sites.cs.ucsb.edu/~ckrintz/papers/ASPLOS-98-CCDP.pdf), [PMU-guided structure layout](https://www.sciencedirect.com/science/article/abs/pii/S1007021411700220), [annotation-guided AoS-to-SoA (2025)](https://arxiv.org/html/2502.16517v1), [region-based selective copying, PACT 2009](https://www.computer.org/csdl/proceedings-article/pact/2009/3771a338/12OmNwoPtnl)) becomes a type-level optimization in HILANG:

```text
@[layout(soa), hot_fields(x, y)]
structure Particle where
  x : {v : Float | finite v}
  y : {v : Float | finite v}
  payload : 1 Blob
```

| Pass | Consumes | Transformation |
|---|---|---|
| `field-hotness` | profile + refinement-guarded field accesses | Splits hot/cold fields into separate arrays; cold data leaves the hot cache lines |
| `aos-to-soa` | `layout(soa)` + access summaries | Converts array-of-structs to structure-of-arrays; updates every `index` proof accordingly |
| `tagged-repr` | `range` refinements + padding proofs | Pointer tagging / NaN boxing / small-integer unboxing; sentinel uniqueness re-checked after packing |
| `prefetch-place` | `@[prefetch]` / `@[prefetch(d)]` loops + induction strides | Emits architecture-specific prefetch hints for gathers and line-or-longer strides, where the measured cost model predicts a gain; no prefetched index can trap and no prefetch faults |
| `numa-place` | `@[numa(node)]` + footprint grades | Places a function's regions (or its own allocations) on the declared node: `mbind` of their footprint at region creation |

All layout changes are followed by `ReflCert` re-validation and by re-running `repr` hint checks (F18).

On HILANG every pass of this section is a CORE rewrite the kernel re-admits (`crates/hi-domains/src/domains/systems.rs` `datalayout`, `linmem`):

* `footprint-grade` bounds the arena bytes of every function (constant-length arrays, boxed constructors, callees; a recursion that allocates on each call, a run-time length or a copying update is unbounded) and rejects a `@[footprint(n)]` function above n bytes; its byte model (constructor sizes, non-allocating builtins and operations) is the allocation bound's (specification §2.3, RESOURCE-CONTRACT).
* `field-hotness` reorders a structure's fields so the `@[hot_fields(…)]` come first; `aos-to-soa` turns `Array S` of a `@[layout(soa)]` structure into one array per field, unpacking the columns into the parameters of functions whose every use is a direct call; `tagged-repr` gives a `@[layout(tagged)]` type the cheapest proved word representation.
* `prefetch-place` reads a `@[prefetch]` function as a loop: a parameter every self-call advances by a constant is an induction variable, one passed unchanged is invariant. A read `array_get A e` of an invariant array gets `array_prefetch A e′` before it, e′ being the index d iterations ahead, when e is a gather (it reads another invariant array at an affine index; the prefetch's own read is guarded in bounds and its divisors positive) or a stride of at least one cache line. The prefetched index uses wrapping arithmetic, and `array_prefetch` never faults, so nothing traps that did not before. d is 300 cycles over the estimated cycles of one iteration (4 ≤ d ≤ 64), at most 32 KiB ahead for a stride; `@[prefetch(d)]` fixes it. The model is fitted to measurements on x86-64 (one core, 128–256 MiB arrays): a gather saved 17–19% at d ≥ 16; a stride of one line gained 7–9%, 512 bytes 3–4%, a page 3% at 32 KiB ahead and lost 3.5% at 128 KiB; strides inside a line lost (55% at stride 1), so they get no prefetch and the pass records why. The backend emits `prefetcht0` (x86-64), `PRFM PLDL1KEEP` (AArch64), `prefetch.r` with Zicbop (RISC-V), nothing on Wasm and eBPF (`docs/architecture/backend.md`).
* `numa-place` binds, for a `@[numa(node)]` function (node 0–63), each region it creates, or its own allocations when it creates none, with `numa_bind node bytes` at the start: bytes is the scope's footprint bound, and on Linux the backend calls `mbind` (`MPOL_PREFERRED`, `MPOL_MF_MOVE`) on the pages from the arena pointer to that many bytes past it. A scope with no static footprint is rejected. Placement changes no value; a machine without the node keeps the pages where they are; other targets place nothing.

### 13.4 Post-link binary optimization: `hybolt`

Source-level optimization is not enough for maximum speed. HILANG ships `hybolt`, a post-link optimizer inspired by [BOLT (CGO 2019)](https://aaupov.github.io/blog/2023/07/09/pgo), [Lightning BOLT (CC 2021)](https://dl.acm.org/doi/10.1145/3446804.3446843), [BOLT on AArch64 tutorial (LLVM 2025)](https://llvm.org/devmtg/2025-10/slides/tutorials/mpeis.pdf), [Kernel optimization with BOLT (LWN 2024)](https://lwn.net/Articles/993828), [AutoFDO and Propeller (LWN 2024)](https://lwn.net/Articles/995397), [Linux Propeller docs](https://docs.kernel.org/dev-tools/propeller.html), and the 2025 evaluation of binary feedback-directed optimization ([Are We There Yet?](https://csslab-ustc.github.io/publications/2025/binary-opt.pdf)).

`hybolt` runs on the final ELF, using metadata embedded by our linker (source spans, effect rows, grades, function boundaries, cold-path marks):

* **Function reordering and basic-block layout** driven by profile counts *and* static grades, so agent-generated code without profiles still gets cold-path separation from the `exn<E>` and `trace` effects.
* **Huge-page and TLB-aware segment layout** for data regions with `Footprint` grades above a target threshold.
* **Relocation-aware layout** in the Propeller spirit, preserving PIE correctness and CFI/shadow-stack metadata.
* **Stale profile matching** in the style of [Stale Profile Matching (2024)](https://arxiv.org/html/2401.17168v1): when an agent edits a function, the compiler maps old profile data by contract hash rather than discarding it.
* **Translation validation**: the reordered binary is checked for semantic equivalence against the pre-BOLT binary using the same SMT validator as §4.5; a failed check rejects the optimized artifact.

Profiles are CAS inputs, hashed into action keys. `hybolt` supports all three target ISAs; the AArch64 path is a first-class target, not an afterthought.

### 13.5 Zero-copy I/O and kernel bypass as typed effects

Modern systems research shows that kernel interfaces dominate CPU cycles unless bypassed: [io_uring for high-performance DBMSs (VLDB 2025)](https://www.informatik.tu-darmstadt.de/media/systems/pdf_publications/iouring_vldb.pdf), [Pegasus unified kernel bypass (EuroSys 2025)](https://www.cs.purdue.edu/homes/pfonseca/papers/eurosys25-pegasus.pdf), [Opening Up Kernel-Bypass TCP Stacks (USENIX ATC 2025)](https://www.usenix.org/system/files/atc25-awamoto.pdf), [A Wake-Up Call for Kernel-Bypass on Modern Hardware (2025)](https://www.informatik.tu-darmstadt.de/media/systems/pdf_publications/wakeup_call_damon.pdf), [CoRD converged RDMA dataplane](https://arxiv.org/html/2309.00898v1), [SmartNIC-offloaded RDMA storage (2025)](https://arxiv.org/html/2509.13997v1).

New effects and capabilities:

```text
effect IoUring(Ring)  { submit : Sqe -> 1 Ring; reap : 1 Ring -> Cqe }
effect Rdma(QP)       { post_recv, post_send, poll_cq : ... }
effect KernelBypass   { ... }   -- requires cap<HUGEPAGE>, cap<PCIe>, cap<IOVA>
```

Because buffers are linear, submission and completion transfer ownership; the compiler *proves* that no intermediate copy exists and that a buffer is not reused before completion. Session types (§3.2) describe the wire protocol, so a receive can only be issued in a state where the peer is allowed to send. New passes:

| Pass | Consumes | Transformation |
|---|---|---|
| `zero-copy-lower` | linear buffer + `IoUring` effect | Turns logical reads/writes into SQE/CQE submissions with registered buffers; no bounce buffers |
| `rdma-lower` | `Rdma(QP)` + session state | Declined on every supported target (below) |
| `poll-vs-intr` | `@[poll]` | Chooses busy-polling over the blocking (interrupt-driven) read for the reads of a `@[poll]` function |
| `nic-offload` | target capability | Declined on every supported target (below) |

On HILANG (`crates/hi-domains/src/domains/systems.rs` `netio`): `zero-copy-lower` turns a write of a concatenation (`perform Io.write(fd, a ++ b)`, `print`/`println` of one) into one write per part from the parts' own memory, the parts evaluated first in order; the joined buffer is never built. `poll-vs-intr` places `perform Io.poll(fd)` before every read of a `@[poll]` function (`Io.read`, `Io.readAll`, `readStdin`, `readAllStdin`); `Io.poll` is an operation of std::io's `Io`, which on Linux spins on `ppoll` with a zero timeout (again while nothing is ready or the call was interrupted) until the descriptor is readable, at end of file or failed, so the read returns at once and the thread is never put to sleep waiting for the data. The rewritten functions and their callers gain `Io.poll` in their rows; on Wasm, eBPF and freestanding targets the poll returns at once and the read blocks.

`rdma-lower` and `nic-offload` are declined, with these reasons in every manifest. RDMA: a queue pair is reached only through a vendor user-space provider (rdma-core's libibverbs with the adapter's mlx5, efa, bnxt_re… driver, which maps the doorbell pages and writes work-queue entries in the device's own format); HILANG programs are static and make only the system calls their effects declare, and the uverbs ioctl ABI leaves the work-request layout to each provider, so no target can emit queue-pair operations without linking a vendor driver. NIC offload: no supported target declares a NIC — x86-64, AArch64 and RISC-V Linux programs reach checksum, segmentation and framing offloads only through the kernel's socket stack (ethtool features the administrator sets), std has no socket effect whose framing could move, and the Wasm and eBPF targets run on no NIC; a SmartNIC or DPU is programmed through its vendor SDK, which no HILANG target links.

### 13.6 Hardware memory safety with measured cost

Hardware-assisted safety is now quantified: [ARM MTE Performance in Practice (USENIX Security 2026)](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_noh.pdf), [Sweet or Sour CHERI: Arm Morello characterization (IISWC 2025)](https://eprints.gla.ac.uk/362548/2/362548.pdf), [CHERI survey (ACM CSUR 2026)](https://dl.acm.org/doi/10.1145/3833870), [limitations and opportunities of hardware isolation (USENIX ATC 2024)](https://www.usenix.org/system/files/atc24-chen-xiangdong.pdf), [hardware-assisted memory safety in production (2026)](https://arxiv.org/html/2610.11525v1).

Extension to §5: target features `mte`, `mpk`, `cheri-purecap` are declared in the triple and gated by capabilities. The compiler emits tag/MPK/CHERI checks only where a linear/refinement proof cannot discharge the access; each emitted check increments a `SafetyChecks` grade reported in the manifest. In freestanding CHERI mode, `cap<...>` values map directly to capability registers, giving provenance-checked device access with no software bounds checks. This turns the "safety vs speed" tradeoff into a measured, auditable quantity instead of a guess.

### 13.7 Agent correctness loop: proof repair and CEGIS

Recent work on verified agentic code generation — [ExVerus: proof repair via counterexamples (ICML 2026)](https://proceedings.mlr.press/v306/yang26bt.html), [AxDafny: agentic verified generation in Dafny (2026)](https://arxiv.org/html/2606.32007), [P3: joint program-and-proof planning (2026)](https://arxiv.org/html/2608.09277), [inductive-deductive synthesis of verified systems (2026)](https://arxiv.org/html/2605.23109), [VERINA benchmark (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/file/41b8c80f9113b9f8e2e129447221682a-Paper-Conference.pdf), [AutoSpec: safety rule evolution for LLM agents (2026)](https://arxiv.org/abs/2606.24245) — maps directly onto HILANG's existing proof infrastructure:

| New tool / pass | Mechanism |
|---|---|
| `hirepair` | On a failing candidate of a std::synth problem, runs counterexample-guided repair: each counterexample becomes an example, the candidate is re-synthesized in bounded rounds, and every candidate is checked against all examples before it is reported |
| `cegis-loop` | Synthesizes a candidate against a `Spec` (a HILANG predicate over inputs and output) by counterexample-guided inductive synthesis: the predicate is checked on a bounded input box, each counterexample refines the example set, until the candidate satisfies the spec or the budget ends |
| `joint-proof-plan` | Checks a `Plan` of HILANG functions (code sketch and invariant together): the invariant must hold initially and be preserved by every step on a bounded box, so a plan whose proof is impossible is rejected with the counterexample before any code is written |
| `rule-evolve` | Admits a `@[learned]` rule only as a kernel-proved theorem whose hypotheses are satisfiable; a rule without a proof, or one that holds only vacuously, is rejected |
| `verina-suite` | Reports the module's Verina-format tasks (`@[verina]` functions: contracts as specification, body as implementation, kernel certificates as proof) and the rate the kernel verified; synthesized programs never count |

This closes the loop: the same facts that make binaries fast also make agent-generated code correct, and failed correctness attempts produce counterexamples that feed back into faster convergence.

### 13.8 Additional grades and manifest fields

| Grade | Meaning |
|---|---|
| `Footprint ≤ bytes` | Peak live memory from stack and explicit regions only; every byte has a proved deallocation point |
| `Locality ∈ {L1,L2,L3,NUMA}` | Target cache/NUMA level of hot data after layout passes |
| `ColdFraction ≤ x` | Fraction of bytes in cold sections after `hybolt` |
| `ZeroCopy = true` | Proven absence of intermediate I/O buffers |
| `SafetyChecks ≤ n` | Emitted hardware safety checks per path |
| `RegionDepth ≤ k` | Maximum nesting of active linear regions |
| `Reliability ≤ …` | From §11.3: retry/timeout/partial-failure budgets |

All grades are included in `.note.hilang.manifest` and in the LSP hover surface, so an agent can see the exact memory/speed/correctness envelope of any function before editing it.


## 14. Cross-language idea synthesis

This section is the "bring all their ideas in" pass. It surveys current production and research languages, extracts the mechanisms that are actually load-bearing, and states how HILANG absorbs them. HILANG has no compatibility constraint, so ideas are taken in their strongest form rather than diluted for existing syntax.

### 14.1 Survey and adoption map

| Language / system | Load-bearing idea | HILANG adoption | Source |
|---|---|---|---|
| Rust | Ownership, borrowing, lifetimes; const generics; async/futures | Our QTT `1` already gives ownership; add explicit `borrow`/`consume`/`copyable` surface, lifetime regions as grades, and `async` as `io` + session effects rather than a runtime state machine | [Rust Book: Ownership](https://doc.rust-lang.org/stable/book/ch04-01-what-is-ownership.html), [Generics & Lifetimes](https://doc.rust-lang.org/stable/book/ch10-00-generics.html), [Async](https://doc.rust-lang.org/stable/book/ch17-00-async-await.html) |
| Zig | `comptime` staged evaluation, explicit allocators, compiler as build system | Add `comptime { … }` blocks (fully staged and checked) and make allocator capabilities explicit in every allocation effect; the compiler and build tool share one CAS (§6.2) | [Zig docs](https://ziglang.org/documentation/master/), [comptime guide](https://zig.guide/language-basics/comptime) |
| Swift | Noncopyable values, `Copyable` protocol, opaque result types | Map `Copyable` to multiplicity `ω` and noncopyable to `1`; add `consume`/`borrow` operators and opaque refinement abstraction (`some {v:T\|φ}`) | [SE-0390](https://github.com/apple/swift-evolution/blob/main/proposals/0390-noncopyable-structs-and-enums.md), [Swift types](https://docs.swift.org/main/documentation/the-swift-programming-language/types/) |
| Scala 3 | `given`/`using` contextual parameters, opaque types | Erased `0 ord : LawfulOrd Int` dictionaries become contextual `given` instances with law checking; opaque types become abstract refinement boundaries | [Scala 3 features](https://docs.scala-lang.org/scala3/book/scala-features.html), [Opaque types](https://docs.scala-lang.org/scala3/book/types-opaque-types.html) |
| Kotlin | Contracts on higher-order functions (`callsInPlace`) | Effect rows gain call-contract annotations: a higher-order function declares how many times it invokes its callback; this grades multi-shot continuations and enables fusion | Contract concept (design input; HILANG implements its own checked form) |
| OCaml 5 / Multicore OCaml | `perform` + deep handlers, domains and concurrency | Adopt delimited-continuation semantics for handlers (multi-shot resumption requires `ω`), but keep static effect safety that OCaml deliberately omits | [OCaml effects manual](https://ocaml.org/manual/5.5/effects.html), [Multicore OCaml](https://github.com/ocaml-multicore/parallel-programming-in-multicore-ocaml/blob/main/README.md) |
| Effekt | Lexical effect handlers, effect safety, lightweight effect polymorphism | Handlers are lexically scoped; effect rows are checked at every boundary; polymorphism is preserved by row variables | [Effekt concepts](https://effekt-lang.org/docs/concepts), [Lexical handlers](https://effekt-lang.org/) |
| Unison | Abilities in function types; content-addressed definitions by hash | Adopt ability-style notation `A ->{e} B` as sugar for our effect row, and term-level hashes: every definition is identified by the hash of its syntax tree, aligning source identity with CAS identity | [Abilities](https://www.unison-lang.org/docs/language-reference/abilities-and-ability-handlers/), [Hashes](https://www.unison-lang.org/docs/language-reference/hashes/) |
| Pony | Object capabilities plus reference capabilities (`iso`, `val`, `box`, `trn`, `tag`) expressed as *deny* properties | Add a deny-capability lattice to linear tokens: `iso` = transfer-only, `val` = immutable-shareable, `box` = readable-shareable. Actor messages require `iso`/`val`; data races remain unrepresentable | [Pony object capabilities](https://tutorial.ponylang.io/object-capabilities/object-capabilities.html), [Deny capabilities paper](https://www.ponylang.io/media/papers/fast-cheap.pdf), [Principled design](https://www.ponylang.io/media/papers/a_prinicipled_design_of_capabilities_in_pony.pdf) |
| Verona | Concurrent ownership of linear regions; immutable regions shareable | `alloc<Region>` gains transfer semantics and region-level collection; immutable regions may cross concurrency boundaries with zero copying | [Verona publications (incl. PLDI 2025 dynamic region ownership)](https://microsoft.github.io/verona/publications.html) |
| Vale | Generational references for use-after-free safety | Opt-in `repr[generational]` representation: each allocation carries a generation, each reference a checked epoch; the compiler proves no stale dereference or emits a single bounded check | [Vale memory-safety design notes](https://brain.tamnd.com/research/memory-management/ownership/) |
| Roc | Pure `->` vs effectful `=>`; all effects come from the platform boundary | Adopt notation sugar `=>` for a function with a nonempty row, and enforce that effects originate only from platform-declared operations — user code cannot invent ambient side effects | [Roc functions](https://roc-lang.org/docs/main/langref/functions/), [Roc functional model](https://www.roc-lang.org/functional) |
| GHC Haskell | Linear arrow `%1 ->`, Core Lint | Our multiplicities are `0/1/ω`; add a Core-Lint-style independent checker for every IR layer, not just Core | [GHC linear types](https://ghc.gitlab.haskell.org/ghc/doc/users_guide/exts/linear_types.html) |
| Agda / Coq / Lean | Dependent types, reflection, equation compilers | Already foundational (§2); add Agda-style termination checking and Lean-style equation compilation as alternative front ends for proofs | [Agda docs](https://agda.readthedocs.io/en/stable/getting-started/what-is-agda.html), [Lean 4](https://lean-lang.org/theorem_proving_in_lean4/Dependent-Type-Theory) |
| Dafny | Always-on verifier with counterexamples | LSP proof-state hover + `hirepair` counterexample feedback already implement this; adopt "verification as you type" as the default REPL mode | [Dafny](https://github.com/dafny-lang/dafny) |
| Mojo | Ownership plus first-class `SIMD[dtype, length]` | Add `SIMD[n,T]` builtin with refinement-proven length, target-specific vector graders, and integration with `poly-schedule` (§13.1) | [Mojo ownership](https://mojolang.org/docs/manual/values/ownership), [Mojo SIMD](https://mojolang.org/docs/std/simd/SIMD) |
| Julia | Multiple dispatch | Multi-method generic functions where dispatch coherence and overlap are checked by SMT; each method carries its own effect/grade summary | Multiple dispatch as language concept (design input) |
| Carbon | Performance as a first-class language goal; generics designed for evolution | Keep the performance and generic-design principles, reject C++ interop and incremental adoption as explicitly out of scope | [Carbon goals](https://docs.carbon-lang.dev/docs/project/goals.html), [Generics goals](http://docs.carbon-lang.dev/docs/design/generics/goals.html) |
| Turborepo | Build system explicitly for coding agents; remote caching so agents never repeat work | Adopt the same contract for `hibuild`: cache keys include agent task identity, and remote cache hits are surfaced as first-class telemetry | [Turborepo](https://turborepo.dev/) |
| GraalVM Truffle | Self-optimizing AST interpreters, specialization, splitting/monomorphization | `hirepl` uses a self-optimizing evaluator that specializes AST nodes on observed types and proof facts; hot functions graduate to the JIT path | [Truffle framework](https://www.graalvm.org/latest/graalvm-as-a-platform/language-implementation-framework/) |
| WebAssembly Component Model / WASI 0.2–0.3 | WIT interface types, canonical ABI, cross-language composition | Add optional `component` export: HILANG module signatures become WIT-like interfaces; do **not** assume WasmGC crosses the canonical ABI (still linear-memory based; GC support is a pre-proposal) | [WASI releases](https://wasi.dev/releases), [Component Model repo](https://github.com/WebAssembly/component-model), [GC canonical ABI pre-proposal](https://github.com/WebAssembly/component-model/issues/525) |
| eBPF verifier style | Static bounded-loop and safety checking at load time | Our kernel checker (F19) already does this for proofs; adopt verifier-style diagnostics with concrete execution traces for capability violations | Verifier concept (design input) |

### 14.2 Concrete syntax and semantics added

```text
-- borrow / consume from Rust + Swift, typed by QTT
let y = borrow x in { ... }          -- ω read-only view, region-scoped
consume(x)                           -- explicit linear move; x unusable after
instance copyable T                  -- asserts ω multiplicity with law proof

-- comptime from Zig, staged and checked
comptime { let tbl = build_table(); emit tbl }

-- deny capabilities from Pony, mapped to multiplicities
(1 r : cap<Dev, R|W, iso>)           -- unique, transfer-only
(r : cap<Dev, R, val>)               -- immutable, shareable
(r : cap<Dev, R, box>)               -- readable, shareable

-- Roc-style effect arrow sugar and platform boundary
f : A => B        -- sugar for A -{platform effects | e}-> B
platform io, clock, random           -- only platform may introduce them

-- Scala-like contextual laws, opaque refinements, Julia-like dispatch
given ord : LawfulOrd Int
opaque Distance = {v : Nat | v < 1000}
multimethod area (c : Circle) : ...
multimethod area (r : Rect)   : ...

-- Mojo-like SIMD and component export
v : SIMD[8, Float32]
component export "metrics" { fn observe : Metric -> {} }
```

### 14.3 New passes and tools

| Pass / tool | Consumes | Transformation |
|---|---|---|
| `borrow-check` | `borrow` regions + lifetimes | Verifies every view is dominated by its owner and dies before mutation |
| `deny-cap-check` | `iso`/`val`/`box` modes | Enforces Pony-style deny properties; rejects actor messages carrying mutable aliases |
| `comptime-eval` | `comptime` blocks | Executes staged code in a deterministic sandbox; result hashed into the build key |
| `dispatch-coherence` | multi-method sets | SMT-proves non-overlap or explicit precedence; attaches per-method effect/grade summaries |
| `simd-lower` | `SIMD[n,T]` + refinement on n | Target-specific vector lowering integrated with `poly-schedule` and `vectorize` |
| `platform-boundary-check` | `platform` declarations | Rejects any effect operation not declared by the platform |
| `generational-ref` | std::genref references | Emits generation checks and proves epoch monotonicity |
| `region-transfer` | Verona-style linear regions | Moves whole regions between owners without per-object writes |
| `opaque-refine` | `opaque` refinements | Hides the predicate from clients while keeping the proof in the interface artifact |
| `self-opt-jit` | observed AST types/facts | Specializes REPL/interpreter nodes; graduates hot code to the JIT path |
| `component-export` | module signature + WIT-like interface | Generates component interface and linear-memory canonical ABI wrappers |

`hicomponent` is added to the toolchain as the component-export/binding generator.

On HILANG generational references are the library `std::genref`: a generation table (`generations n`, an `Array Int`) holds a generation per slot, `genRef g s` is a `GenRef` of slot s at its current generation (its epoch), `genFree g s` increments the slot's generation, and `genGet g vals r` reads `vals` at r's slot through `generation_check`, which traps with exit status 79 (choices.md C2) when the slot's generation is no longer r's epoch: a stale alias never reads the slot's new occupant. `generational-ref` proves epoch monotonicity — `genFree` is the only write of a table and adds one with checked arithmetic, so a generation never wraps back, and a function that writes an array it also uses as a table is rejected at the write — and removes the check of every `genGet g vals r` whose r was bound by `genRef g s` to the same table variable g (tables are values, so no free can lie between); every other read keeps its one bounded check.


## 15. Further cutting-edge concepts and stack-wide ideas

This is the next research pass into areas not yet covered: gradual contracts and blame, fusion/deforestation, self-adjusting computation, compiler-level automatic differentiation, formal memory models, software fault isolation, heterogeneous and distributed compilation, and probabilistic/quantum effects.

### 15.1 Contracts, blame, and gradual boundaries for agent output

Higher-order contracts with blame ([Findler & Felleisen; Correct Blame for Contracts, POPL 2011](https://users.soe.ucsc.edu/~cormac/papers/popl11.pdf)), gradual typing criteria ([Siek et al.](https://jsiek.github.io/home/refined-criteria-gradual.pdf)), type-directed operational semantics for gradual types ([JFP 2023](https://www.cambridge.org/core/journals/journal-of-functional-programming/article/typedirected-operational-semantics-for-gradual-typing/23C24089997FFBD4FA74409892D244BD)), open-world soundness and collaborative blame ([POPL 2017](https://dl.acm.org/doi/10.1145/3009837.3009849)), and "well-typed programs can't be blamed" ([Wadler & Findler](https://link.springer.com/chapter/10.1007/978-3-642-00590-9_1)) matter here for one concrete reason: agents frequently receive untyped data (JSON, tool output, other languages' values) at boundaries.

HILANG adopts a **blame-aware boundary calculus**:

```text
boundary AgentTool : dynamic
  decode  : JSON ->? {v : Config | valid v}   -- `->?` inserts checked cast
  blame   : AgentTool                          -- labels the responsible party

effect blame<E> { fail : E -> a }              -- defined, not UB
```

Any cast failure attributes blame to the boundary name and prints the exact refinement predicate that failed; this becomes a structured LSP diagnostic consumed by `hirepair`. Static code never gets blamed for a dynamic boundary's fault, preserving the gradual-typing theorem in our setting. New passes: `contract-boundary-insert` (turns `boundary` declarations into casts) and `blame-track` (propagates labels through higher-order values).

### 15.2 Fusion and deforestation as proof-driven passes

Shortcut/deforestation work ([Gill, Peyton Jones & Launchbury](https://wiki.haskell.org/Research_papers/Compilation), [Lightweight fusion by fixed-point promotion, POPL 2007](https://www.cs.ise.shibaura-it.ac.jp/~sasano/pub/OhoriSasanoPOPL07.pdf)), stream fusion to completeness ([Kiselyov et al.](https://arxiv.org/html/1612.06668v1)), vector-instruction exploitation via generalized stream fusion ([ICFP 2013](https://simon.peytonjones.org/assets/pdfs/exploiting-vector-instructions.pdf)), and staged generic programming ([MetaOCaml, Yallop](https://www.cl.cam.ac.uk/~jdy22/papers/staging-generic-programming.pdf)) give us a complete story for eliminating intermediate structures.

Adoption:

* `stream-fuse` uses proven laws plus linearity to remove intermediate lists/vectors/trees. Because a linear producer's output is consumed exactly once, fusion legality is a type fact, not a heuristic.
* `vector-fuse` combines stream fusion with `poly-schedule` (§13.1) and `simd-lower` (§14.3) to deliver fused loops that emit vector instructions with no intermediate buffers.
* `comptime` staged generic operations (§14.2) specialize container representations at compile time, removing dictionary and wrapper overhead without runtime cost.

Every fusion emits a `ReflCert` relating producer/consumer composition to the fused term; failed certificates reject the rewrite.

### 15.3 Self-adjusting computation: incrementalism inside compiler *and* program

Adapton ([PLDI 2014](https://dl.acm.org/doi/10.1145/2666356.2594324), [site](https://adapton.org/)), nominal incremental computation with names ([arXiv 1503.07792](https://arxiv.org/html/1503.07792v6)), and self-adjusting computation ([PEPM 2009](https://dl.acm.org/doi/10.1145/1480945.1480946)) show that demand-driven recomputation can be asymptotically faster than rerunning from scratch.

Adoption:

* The query engine (§4.1) gains **nominal keys**: agent edits are named by term hashes (Unison-style, §14.1), so an edit to one function invalidates only that function's dependency cone even when surrounding text shifts.
* User programs may opt into `effect incr<Adapton>`; the compiler inserts dependency graphs around annotated computations and reuses results across input changes with proof of consistency. The grade `ReuseSpeedup` is reported.
* `hibuild` dynamic subplans (§6.2) use the same self-adjusting mechanism: a changed solver result re-derives only affected specialization actions.

### 15.4 Automatic differentiation as a compiler effect

Enzyme ([NeurIPS 2020 paper](https://proceedings.neurips.cc/paper_files/paper/2020/file/9332c513ef44b682e9347822c2e457ac-Paper.pdf), [reverse-mode GPU extension](https://dl.acm.org/doi/10.1145/3458817.3476165)), a common AD interface ([JMLR 2026](https://www.jmlr.org/papers/volume27/25-1024/25-1024.pdf)), and backend-agnostic AD ([AbstractDifferentiation.jl](https://arxiv.org/html/2109.12449v2)) establish AD as a compiler transformation rather than a library trick.

HILANG adds `std::ad`:

```text
@[native] effect AD {
  jvp  : (Float -> Float) -> Float -> Float -> Float                    -- jvp f x dx
  jvp2 : (Float -> Float -> Float) -> Float -> Float -> Float -> Float -> Float
}
```

The compiler is the handler of `AD`. `ad-lower` generates, from the CORE body of every `@[grad]` function of Float parameters, its forward-mode derivative `f_jvp` (the point, then one tangent per parameter; a Jacobian-vector product) by the chain rule on each operation, in A-normal form so each intermediate value is computed once; calls of other `@[grad]` functions use their derivatives, and conditionals differentiate each arm under the same condition. Each derivative is compared with central finite differences of its function at sample points before it is added, and the kernel re-admits it like any other rewrite. Every `jvp`/`jvp2` operation becomes a call of the derivative and the effect leaves every row. Arithmetic other than `+ - * /`, negation and `float_sqrt`, recursion among `@[grad]` functions, and `jvp` of a function not marked `@[grad]` are rejected at the offending source.

### 15.5 Formal memory models and litmus testing

Stacked borrows ([PACMPL 2020](https://dl.acm.org/doi/10.1145/3371109)) and the ongoing work on a memory model for Rust in the Linux kernel ([LWN 2024](https://lwn.net/Articles/967049)) show that aliasing models and memory models must co-evolve. HILANG has **no data races by construction** (uniqueness from `1`, shareability from `val`/`box`), but the `atom<L>` effect still needs an axiomatic concurrency model.

Adoption: define an explicit axiomatic model for `atom<L>` with acquire/release/acquire-release grades; generate litmus tests from refinements and check them with a herd-style exhaustive exploration in `hitest` (`memory-model-check`, `litmus-gen`). `borrow` regions get stacked-borrow-style validity stacks: a `borrow` view may not outlive or mutate through an invalidated path; violations are compile errors with a concrete access trace, never UB.

### 15.6 Software fault isolation and capability OS ideas

Lightweight Fault Isolation ([ASPLOS 2024](https://dl.acm.org/doi/10.1145/3620665.3640408)) reports full software isolation of loads/stores/jumps with ~7% overhead; Capsicum ([CACM](https://cacm.acm.org/research/a-taste-of-capsicum)) demonstrates practical Unix capabilities; WASM sandbox hardening ([WaSC 2026](https://dl.acm.org/doi/pdf/10.1145/3795882?download=true)) shows how system-interface decoupling strengthens isolation.

Adoption:

* `effect sfi<LFI>` allows an agent's untrusted extension to be compiled into a sandbox with checked memory and control transfers; the target ISA's guard-register scheme is selected at codegen.
* Capability OS principle: freestanding mode has no ambient authority; every device, interrupt, and syscall equivalent is a `cap<...>` passed explicitly (§5.3). seL4-style least-authority design is the model, enforced by types rather than by convention.
* `hicomponent` (§14.3) emits components whose WIT surface is the only authority boundary; combined with `sfi<LFI>`, untrusted components cannot escape.

### 15.7 Heterogeneous, tensor, and distributed compilation

Triton ([docs](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)), Triton-distributed with overlapping kernels ([2025](https://arxiv.org/html/2504.19442)), the Triton-vs-Halide comparison ([CASCON 2024](https://research.ibm.com/publications/triton-vs-halide-exploring-coupled-and-decoupled-machine-learning-kernel-languages)), the deep-learning compiler survey ([Intelligent Computing](https://spj.science.org/doi/10.34133/icomputing.0040)), and the CRDT survey ([ACM CSUR 2024](https://dl.acm.org/doi/abs/10.1145/3695249)) extend the stack beyond a single CPU.

Adoption:

* New target classes `gpu`, `npu`, `distributed` alongside `cpu`; target feature grades include memory bandwidth and interconnect latency.
* `effect tensor<Shape>` derives shapes and layouts from refinements; lowering reuses `POLY`, `simd-lower`, and the e-graph rewrite set, with Triton/Halide-style schedule separation exposed as checked schedule annotations.
* Triton-distributed's overlapping kernels inspire `overlap<Latency>` effects: sessions with communication and computation may overlap only when effect rows commute, which our checker proves.
* `crdt` datatypes carry law proofs of commutativity, associativity, and idempotence; `crdt-law-check` proves convergence, so distributed state never needs ad-hoc merge tests.

### 15.8 Probabilistic and quantum effects

As forward-looking but fully specified capabilities: `effect prob<Dist>` makes sampling/observation explicit with graded entropy budgets, and `effect quantum<Qubit>` makes qubits `1`-multiplicity capabilities so no-cloning is enforced by QTT. Both reuse effect handlers for interpretation (simulation, hardware backend) and produce certificates for statistical or unitary equivalence. These are designed here rather than adopted from a single cited source; they are included because the language must not preclude them.

### 15.9 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `contract-boundary-insert` | `boundary` declarations | Inserts checked casts with blame labels |
| `blame-track` | higher-order contracts | Propagates blame labels through closures and handlers |
| `stream-fuse` | `std::list` map/filter stages ending in foldl, foldr, sum, length or a list | One generated loop per pipeline, no intermediate list; applied when the stage functions are pure, total and cannot be told apart by their traps in the new order; the kernel re-admits the loop |
| `vector-fuse` | `std::vector` vecMap/vecZip stages ending in vecFold, vecSum or an array | One counted loop over the source array, its accesses bounded by the loop's precondition (the form the backend's loop vectorizer splits into SIMD lanes), no intermediate array |
| `incr-name` | `@[incr]` pure total functions of Int arguments | Names each call by its arguments and records its result in a table the outermost call allocates; recursive calls reuse recorded results, so overlapping dependency cones are computed once |
| `ad-lower` | `@[grad]` Float functions, `std::ad`'s AD effect | Generates each function's forward-mode derivative `f_jvp` by the chain rule in A-normal form, checks it against central finite differences, and replaces `jvp`/`jvp2` operations by its calls; the compiler is the effect's handler |
| `memory-model-check` | `atom<L>` effects | Verifies axiomatic model on generated litmus tests |
| `litmus-gen` | concurrency refinements | Generates exhaustive litmus programs |
| `sfi-lower` | `@[sfi]` functions | Masks every array and matrix index of the sandboxed code into its object (an out-of-bounds index is reduced modulo the length instead of trapping); a sandboxed function may call only sandboxed or access-free functions; closure calls dispatch over the derived target set |
| `tensor-lower` | element reads of matrix expressions | `matrix_get e i j` of a sum, difference, product, transpose or scaling becomes a generated loop nest computing that element alone (a product is a loop over its inner dimension) after the operations' shape and bounds checks; no intermediate matrix is materialized |
| `crdt-law-check` | CRDT law set | SMT-proves convergence laws |
| `quantum-linear-check` | `quantum<Qubit>` | Enforces no-cloning via QTT multiplicities: `std::quantum` gates are typed `h : 1 Qubit -> Qubit`, a result that consumed a linear qubit is linear, so a cloned qubit is a QTT error; the check also rejects a qubit dropped without measurement |


## 16. Formal foundations, resource analysis, and semantic tooling

This pass brings in the deepest formal-methods and language-foundations results not yet represented: separation logic and RustBelt, proof-carrying code and typed assembly, cubical type theory, normalization by evaluation, automatic amortized resource analysis, abstract interpretation and symbolic execution, persistent memory semantics, K-style executable semantics, row/path-dependent types, optics, and reversible computation.

### 16.1 Separation logic, Iris, and RustBelt: grounding the ownership story

Iris ([POPL 2015](https://dl.acm.org/doi/10.1145/2676726.2676980), [project page](https://iris-project.org/), [lecture notes](https://cs.au.dk/~birke/papers/iris-lecture-notes.pdf)) is a higher-order concurrent separation logic; [RustBelt (POPL 2018)](https://plv.mpi-sws.org/rustbelt/popl18) uses it to prove the soundness of Rust's ownership and unsafe library interfaces. HILANG currently *enforces* ownership by types; these results give us a way to *prove the type system itself sound* and to reason about the low-level code we emit.

Adoption:

* Refinements may contain separation-logic assertions: `p ↦ v`, separating conjunction `∗`, and invariants `inv(I)`. A new `sl-check` pass discharges them with an Iris-inspired proof checker, giving low-level correctness for pointer-manipulating primitives.
* `effect invariant<I>` lets a module declare a shared invariant; entering/exiting requires proving ownership transfer. This is how `atom<L>` and `sfi<LFI>` regions get formal semantics.
* The kernel's soundness argument is sharpened by a RustBelt-style logical-relations model for QTT multiplicities and effect rows; the model is *not* in the trusted binary path, but its proof is shipped in the manifest.

### 16.2 Proof-carrying code and typed assembly language

Necula's [Proof-Carrying Code (POPL 1997)](https://dl.acm.org/doi/10.1145/263699.263712), [foundational PCC (Appel)](https://www.cs.princeton.edu/~appel/fpcc.html), and [Typed Assembly Language (Morrisett et al., TOPLAS 1999)](https://www.cs.cornell.edu/talc/papers/tal-popl.pdf) establish that a binary can carry machine-checkable evidence of its own safety.

HILANG already emits `ReflCert` (§4.5) and manifests (§5.2); we now make them foundational:

* `pcc-emit` packages the proof chain plus a TAL-style typed machine interface into the ELF note section.
* `tal-check` verifies the emitted machine code against that interface before a release artifact is accepted — the verifier is small, independent of the optimizer, and re-runnable by `himanifest verify` on any machine.
* Freestanding binaries use TAL to prove that device capabilities are respected even in the absence of an OS. This is a stronger guarantee than a sandbox: the checker rejects any binary that attempts an unauthorized MMIO access.

### 16.3 Cubical type theory, univalence, and higher inductive types

[Cubical Agda (JFP 2019)](https://www.cambridge.org/core/journals/journal-of-functional-programming/article/cubical-agda-a-dependently-typed-programming-language-with-univalence-and-higher-inductive-types/839F14B5227969B039D7B57AA8272C6B) and [HITs in cubical computational type theory (PACMPL 2019)](https://dl.acm.org/doi/10.1145/3290314) make quotienting and equivalence-preserving reasoning computable.

Adoption: quotients, because many properties agents need ("sorted up to permutation", "same multiset") are quotient properties. On HILANG a function marked `@[quotient(rel)]` is a function on the quotient of its Int parameters by `rel`; `cubical-check` decides with the Omega test that `rel` is reflexive and symmetric and that the function respects it, and rejects a relation or function outside linear arithmetic. Core has no interval type, path type or univalence.

### 16.4 Normalization by evaluation for fast dependent checking

NbE ([machine-checked correctness proof](https://andraskovacs.github.io/pdfs/mscthesis.pdf)) evaluates terms into a semantic domain and reifies normal forms, avoiding repeated syntactic reduction. Our elaborator (F6/F7) and kernel (F19) adopt NbE for definitional equality, with a `NormCost` grade reported in the manifest. This directly reduces compilation latency for the large proof terms agents produce.

### 16.5 Automatic amortized resource analysis

AARA ([two decades survey, MSCS 2022](https://www.cambridge.org/core/journals/mathematical-structures-in-computer-systems/article/two-decades-of-automatic-amortized-resource-analysis/9A47A8663CD8A7147E2F17865C368094), [Resource Aware ML 2 thesis](http://ra.adm.cs.cmu.edu/anon/2023/CMU-CS-23-140.pdf), [AARA with regular recursive types, LICS 2023](https://store.computer.org/csdl/proceedings-article/lics/2023/10175720/1OM4UEPi3KM), [linear bounds for Rust via prophecy potentials, PACMPL 2025](https://dl.acm.org/doi/10.1145/3720492)) infers symbolic resource bounds from types.

Adoption: `aara-infer` is the *inference engine* behind our grade annotations. Agents may write grades explicitly (they remain authoritative), but AARA derives them for unannotated functions and proves the declared ones. Potential functions are attached to datatypes via `Grade` annotations; prophecy potentials handle linear resource transfer. The result is that `cost`, `stack`, `allocation`, and `Footprint` bounds are inferred, not merely checked.

### 16.6 Abstract interpretation and symbolic execution

Abstract interpretation ([Cousot & Cousot foundational work](https://en.wikipedia.org/wiki/Abstract_interpretation), used widely in static analyzers) and symbolic execution ([ACM CSUR survey](https://dl.acm.org/doi/10.1145/3182657)) complement SMT refinements:

* `absint-precheck` runs cheap abstract domains (intervals, congruences, points-to for linear tokens) before SMT, pruning obligations and providing fast agent feedback.
* `symexec` explores path conditions with symbolic values, producing concrete counterexamples when a refinement fails. Its output feeds `hirepair` (§13.7) and the fuzz corpus (§8).

Neither is trusted for correctness; both accelerate and explain the trusted proof pipeline.

### 16.7 Persistent memory and crash consistency

Mnemosyne ([ASPLOS 2011](https://dl.acm.org/doi/10.1145/1950365.1950379)), Memento ([PACMPL 2023](https://dl.acm.org/doi/10.1145/3591232)), Jaaru ([ASPLOS 2021](https://dl.acm.org/doi/10.1145/3445814.3446735)), and Agamotto ([OSDI 2020](https://www.usenix.org/system/files/osdi20-neal.pdf)) show that persistence must be part of the programming model.

Adoption: `effect pmem<PersistentRegion>` with operations `flush`, `dfence`, and `persist`; a `Durability` grade; and `pmem-check`, which proves crash consistency by enumerating crash points in the MIR and checking that every reachable state is recoverable to a declared invariant. Freestanding targets may map `pmem` regions to non-volatile MMIO ranges via capabilities.

### 16.8 K-style executable semantics

The [K framework (Chen & Roșu)](https://fsl.cs.illinois.edu/publications/chen-rosu-2019-setss.pdf) provides rewriting-based executable semantics and formal analysis. HILANG adds `hisem`: a tool that derives a K-style semantics of the `CORE` and `MIR` layers from the language definition (enriched with matching-logic-style reachability rules), then uses the derived interpreter as an **oracle** in differential testing. It is deliberately outside the trusted compiler path; a mismatch between oracle and compiler is a bug report, not a silent overwrite.

### 16.9 Row polymorphism, path-dependent types, and optics

* **Records/variants**: [polymorphic records with set-theoretic types (PACMPL 2025)](https://dl.acm.org/doi/10.1145/3720497) and [extensible data types with ad-hoc polymorphism (2026)](https://dl.acm.org/doi/10.1145/3776662) inform a structural row system for records/variants alongside our nominal datatypes. `row-subtyping` checks record/variant rows with union/intersection/negation refinements.
* **Path-dependent types**: [Foundations of Path-Dependent Types (DOT)](https://chara.epfl.ch/~amin/dot/fpdt.pdf) gives us `p.T` selection on module paths. Combined with term hashes (§14.1), a module's abstract type is identified by its hash, making interface evolution explicit and checked.
* **Optics**: lawful lenses/prisms are first-class values with get/put laws proven by SMT; `lens-law-check` validates them. They let agents express field updates through abstract refinements without exposing representation.

### 16.10 Reversible computation

[Reversible computing from a programming language perspective (2022)](https://www.sciencedirect.com/science/article/pii/S0304397522003619) and [total reversible language expressivity](https://pmc.ncbi.nlm.nih.gov/articles/PMC7345304/) motivate `reverse { … }` blocks: a computation is admitted only when the compiler proves a bijection on its linear state. Reversible blocks give agents provable undo/rollback for freestanding state machines and for speculative effect handlers, with a `Reversible` grade.

### 16.11 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `sl-check` | `Heap` performs + `std::heap` specs | Symbolically executes each function's real `Heap` operations (alloc, read, write, free) over separation-logic assertions and decides the pre/postcondition entailments with a Smallfoot-style prover; a use after free, a leak or a failed postcondition is rejected at the operation |
| `pcc-emit` | `ReflCert` chain + TAL interfaces | Packages the function interfaces and the certificate chain into an ELF note (`--emit pcc`), reads it back and re-checks it before it is returned |
| `tal-check` | encoded x86-64 code | Type-checks the machine code the backend emits in the style of stack-based typed assembly language: stack types at every label, frame-bounded stack accesses, callee-saved registers restored, static jump targets; the arena registers are program-global |
| `cubical-check` | quotient declarations | Decides with the Omega test that a quotient's relation is reflexive and symmetric and that every function on the quotient respects it; keeps the proofs erasable |
| `nbe-normalize` | Core terms | Normalizes every total function's body with the kernel's normalization by evaluation and reports the normal form and its `NormCost` (δ-unfoldings) |
| `aara-infer` | list-recursive functions | Infers a polynomial cost bound for every function that recurses on a list parameter: a conditional costs its costlier branch, and the potential (binomial basis of the list's length) covers every path coefficient by coefficient; a function calling itself twice on the tail, recursing mutually on the same list, or calling a function on a list of unknown length is reported without a bound |
| `absint-precheck` | total Int functions | Interval abstract interpretation with path conditions: reports each function's result interval and the obligations it decides before the solver |
| `symexec` | `@[fuzz]` functions | Enumerates the feasible paths of each `@[fuzz]` function, pruned with the Omega test, and emits a witness input per path, replayed on CORE (`--emit symexec`) |
| `pmem-check` | `std::pmem` effect + `recover`/`invariant` | Enumerates every crash state of a persistent-memory update (each prefix of its flushed and fenced writes) and runs the program's own `recover` and `invariant` on each; an unrecoverable crash state is rejected at the write that is not yet durable |
| `k-sem-gen` | `@[oracle]` entry | Emits the rewrite rules of an executable CORE semantics (`--emit k-semantics`) and tests them differentially against the backend's MIR interpreter on the oracle entry |
| `row-subtyping` | `@[subtype(T)]` structures | Decides each declared structural subtyping with open records: the subtype has every field of the supertype (width) at a subtype (depth: Nat below Int, a stronger refinement, a structural subtype); a failing judgement is rejected at the structure |
| `lens-law-check` | `std::lens` values | Checks the get–put, put–get and put–put laws of every `Lens` exhaustively over a finite model of its types; a violated law is rejected with the counterexample |
| `reversible-check` | `@[reversible]` function pairs | Checks every `@[reversible(inverse)]` function: on every state of a finite model of its type, the inverse undoes it and it undoes the inverse; a failing state is rejected at the function |


## 17. Verifiable computation, concurrency alternatives, and domain-specific compilation

This pass covers remaining paradigms: transactional and deterministic concurrency, typed web/database and hardware construction languages, verifiable computation (zk/IVC/PCD), privacy-preserving compilation (FHE/MPC), and resource-aware smart-contract languages.

### 17.1 Software transactional memory and transactional effects

Composable memory transactions ([Harris, Marlow, Peyton Jones & Herlihy, PPoPP 2005 / CACM](https://timharris.uk/papers/2005-ppopp-composable.pdf), [CACM version](https://cacm.acm.org/research/composable-memory-transactions)), hybrid STM/HTM ([OOPSLA 2016](https://hosking.github.io/links/Chapman+2016OOPSLA.pdf)), and persistent STM ([2021](https://www.pl.informatik.uni-mainz.de/files/2021/08/persistent-STM.pdf)) show that transactions compose where locks do not.

Adoption: `effect stm<T>` with `atomic { … }` blocks. Transactions compose because their effect rows compose; the compiler proves conflict-serializability from linearity/refinements and chooses STM, HTM, or a single-threaded fast path at codegen. Combined with `pmem` (§16.7), transactions can be durable. New pass `stm-lower` inserts read/write-set tracking only where proof cannot exclude conflicts.

### 17.2 Deterministic parallelism and multiparty sessions

The [type and effect system for deterministic parallel Java (OOPSLA 2008)](https://dl.acm.org/doi/10.1145/1640089.1640097) enforces effect disjointness to guarantee determinism. [Session Java](http://dl.ifip.org/db/conf/coordination/coordination2011/NgYPHK11.pdf) and [multiparty session types](http://mrg.doc.ic.ac.uk/publications/a-very-gentle-introduction-to-multiparty-session-types/main.pdf) carry protocols into code.

Adoption: `effect parallel<Disjoint>` requires proof that spawned computations touch disjoint linear regions or commute effects; when proven, the compiler partitions the work statically wherever task sizes are known at compile time; work-stealing (with deterministic results) is used only for task sizes that depend on run-time input. `mpst-check` verifies global protocol projections against each participant's local session endpoint, giving typed distributed protocols without ad-hoc assertions.

### 17.3 Resource-aware sessions and consensus protocols

[Resource-aware session types for digital contracts (CSF 2021 / CMU thesis)](https://www.cs.cmu.edu/~fp/papers/csf21.pdf) add work/span bounds to sessions; [Formalizing a Consensus Protocol using Dependent Session Types](https://zsisco.net/papers/dusty.pdf) shows consensus can be typed.

Adoption: session endpoints carry `Time`/`Cost` grades (§C), and `consensus<Protocol>` is a declared effect with a proved safety/liveness contract. Agents writing distributed code get statically checked quorum behavior; the §50.2 passes (`fault-model-typecheck`, `state-machine-safety`, `liveness-proof`) model-check the program's own replicated state machine under its declared fault model.

### 17.4 Typed web/database and hardware construction languages

Ur/Web ([ICFP 2015 paper](http://adam.chlipala.net/papers/UrWebICFP15/UrWebICFP15.pdf), [manual](http://www.impredicative.com/ur/manual.pdf)) and Ur's [type-level record computation (PLDI 2010)](https://adam.chlipala.net/papers/UrPLDI10/UrPLDI10.pdf) prove that SQL-like queries and web pages can be statically typed end to end. [Chisel (DAC 2012)](https://dl.acm.org/doi/10.1145/2228360.2228584) and [the essence of Bluespec (PLDI 2020)](https://dl.acm.org/doi/10.1145/3385412.3385965) show hardware can be constructed in a typed host language with rule-based semantics.

Adoption:

* `effect query<Schema>`: queries are typed expressions whose result refinement is derived from the schema and the predicate; `query-typecheck` proves no schema mismatch or injection path.
* New hardware target class: `target hw` with `effect hw<Clk,Rst>` and cycle-accurate `Time`/`Area` grades; `hw-lower` emits register-transfer structures and can share the same refinement proofs used for freestanding software peripherals.

### 17.5 Verifiable computation: PCD, IVC, folding, zkVMs

Nova's [folding schemes (CRYPTO 2022)](https://link.springer.com/chapter/10.1007/978-3-031-15985-5_13), [HyperNova](https://eprint.iacr.org/2023/573), [PCD from multi-folding schemes](https://eprint.iacr.org/2023/1282), [Nebula: proving machine executions (IEEE S&P 2026)](https://www.computer.org/csdl/proceedings-article/sp/2026/606500b837/2bojwrCyb9S), and the [Nexus zkVM 3.0 specification](https://specification.nexus.xyz/) make verifiable execution of arbitrary programs concrete.

Adoption: a `zk` target compiles a HILANG function to an arithmetic circuit plus its `ReflCert` chain; `effect zk<Proof>` marks computations whose result must carry a proof. `zk-circuit-lower` and `ivc-lower` produce circuit and recursive-proof forms, and `hizk` explores proof size/verification cost. An agent can therefore emit a binary *and* a machine-checkable proof that the binary computed the specified result — the ultimate extension of proof-carrying code (§16.2).

### 17.6 Privacy-preserving compilation: FHE and MPC

The [SoK on FHE compilers (IEEE S&P 2021)](https://store.computer.org/csdl/proceedings-article/sp/2021/893400b166/1t0x938o5nW), [HECO (USENIX Security 2023)](https://www.usenix.org/system/files/usenixsecurity23-viand.pdf), [HEIR's unified cross-scheme representation (NDSS 2024)](https://www.ndss-symposium.org/wp-content/uploads/2024-67-paper.pdf), [HECATE (CGO 2022)](https://store.computer.org/csdl/proceedings-article/cgo/2022/09741265/1C8FNIiRtMQ), the [tensor compiler with automatic data packing (PACMPL 2025)](https://dl.acm.org/doi/10.1145/3656382), [Parasol (2025)](https://eprint.iacr.org/2025/1144), and the [SoK on general-purpose MPC compilers (IEEE S&P 2019)](https://store.computer.org/csdl/proceedings-article/sp/2019/666000b220/1dlwlbKw4da) show that privacy can be a compiler target.

Adoption: `effect fhe<Circuit>` and `effect mpc<PartySet>` with `Privacy` and `NoiseBudget` grades; `fhe-lower` reuses `tensor-lower` and the HEIR-style unified representation idea, while `mpc-lower` emits protocol-specific operations. Privacy is never implicit: an agent must declare which values are secret (flow lattice, §3.8), and the compiler proves that no secret influences public output beyond the declared policy.

### 17.7 Resource-aware digital contracts and ledgers

[Move Prover (2022)](https://link.springer.com/chapter/10.1007/978-3-030-99524-9_10), the [Michelson dynamic logic (ECOOP 2024)](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECOOP.2024.3), the [survey of smart-contract verification](https://dl.acm.org/doi/fullHtml/10.1145/3464421), and the resource-aware session work above give a typed account of assets and gas.

Adoption: `effect ledger<State>` with linear asset tokens (`1`) so double-spend is a type error; `Gas ≤ n` and `Storage ≤ bytes` grades; `ledger-check` proves state invariants over every transaction path, and `asset-linear-check` proves conservation. This reuses the same QTT machinery as buffers and capabilities — no separate ad-hoc contract verifier is needed.

### 17.8 Extensible effects in the small

Freer-monad and extensible-effect libraries (Kiselyov et al.; Odersky–Brachya extensible effects) influence the *library* surface: effect rows are not just compiler metadata but a composable algebra exposed to agents through `Effect[A]` combinators with law-checked monad/monoid instances. Handlers remain the interpretation mechanism; the combinators erase to the same evidence-passing IR (§4.4).

### 17.9 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `stm-lower` | `stm<T>` + conflict proofs | Inserts read/write sets or selects HTM/single-thread path |
| `deterministic-parallel-check` | `parallel<Disjoint>` | Proves disjointness/commutativity of spawned effects |
| `mpst-check` | global protocol + endpoints | Verifies projection and local traces |
| `query-typecheck` | `query<Schema>` | Proves schema correctness and result refinements |
| `hw-lower` | `hw<Clk,Rst>` + target hw | Emits RTL structures with area/timing grades |
| `zk-circuit-lower` | `zk<Proof>` + Core | Compiles to arithmetic circuits with proof metadata |
| `ivc-lower` | recursive proof requests | Builds folding/IVC proof chains |
| `fhe-lower` | `fhe<Circuit>` + privacy grades | Lowers to homomorphic operations with noise budgets |
| `mpc-lower` | `mpc<PartySet>` | Emits protocol-specific shares and messages |
| `ledger-check` | `ledger<State>` | Proves transaction-path state invariants |
| `asset-linear-check` | linear asset tokens | Proves conservation / no double-spend |

The circuits and protocols are ordinary total functions, read through their data-flow graphs: `@[zk]` over Int (parameters private, result public; `+ − ×` and the `std::field` operations over F_p, p = 2⁶¹ − 1, are circuit operations), `@[ivc(n, s₁, …, s_k)]` for the step of a k-th order recurrence folded n times from s, `@[fhe]` or `@[fhe(η, ρ)]` over Bool, `@[mpc(n)]` over Int for n parties, and `@[hw]` over Int for `hw-lower`. Each artifact is validated against the function's own evaluation and written by `--emit r1cs|plonk|ivc|fhe|mpc|verilog`.


## 18. Reactive time, numerical correctness, speculation safety, and ML-assisted compilation

This pass adds the last major paradigms: synchronous/reactive and intermittent computing, rigorous floating point, higher-rank and coinductive typing, speculative side-channel safety, machine-learned cost models under proof discipline, gradual verification, and an independent Isabelle proof backend.

### 18.1 Synchronous and reactive languages

Esterel ([design, semantics, implementation](https://www.sciencedirect.com/science/article/pii/016764239290005V), [v5 primer](https://www.college-de-france.fr/media/gerard-berry/UPL8106359781114103786_Esterelv5_primer.pdf)), Lustre ([V6 reference manual](https://www-verimag.imag.fr/DIST-TOOLS/SYNCHRONE/lustre-v6/doc/lv6-ref-man.pdf), [verification with Lustre/Lesar](https://www-verimag.imag.fr/TR/TR-2018-11.pdf)), Signal, and the [Reactors deterministic model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2020/Archive/EECS-2020-235.pdf) show that concurrency with logical time can be made deterministic and verifiable.

Adoption: `effect synchronous<Clock>` with `tick` and `emit` operations. A program is a set of reactions over discrete logical instants; the compiler proves absence of instantaneous cycles and derives a worst-case reaction time from the `Time` grade. `sync-clock-check` validates clock relations, and `reactor-schedule` produces a static schedule with deterministic semantics. This directly strengthens freestanding interrupt handlers (§5.3): ISR reactions become typed synchronous reactions with provable bounds. `hisync` is the timing/scheduling exploration tool.

### 18.2 Intermittent and energy-harvesting computation

Chain ([OOPSLA 2016](https://dl.acm.org/doi/10.1145/2983990.2983995)), intermittent execution without hardware support ([OSDI 2016](https://www.usenix.org/system/files/conference/osdi16/osdi16-van-der-woude.pdf)), adaptive dynamic checkpointing ([OSDI 2018](https://www.usenix.org/system/files/osdi18-maeng.pdf)), and the [transient computing survey](https://www.sciencedirect.com/science/article/abs/pii/S1383762122002284) address systems whose power fails unpredictably.

Adoption: `effect intermittent<Checkpoint>` plus an `Energy` grade. `intermittent-checkpoint` places checkpoints by combining AARA (§16.5) with the crash-consistency model (§16.7) and the reversible blocks (§16.10), choosing the minimal set that guarantees forward progress. On a power failure, execution resumes from a typed checkpoint whose state refinement is proved equivalent to the pre-crash state. This is a first-class target mode for bare-metal devices.

### 18.3 Rigorous floating point

Verified FP reasoning ([correct approximation of IEEE 754 for program verification, Constraints 2022](https://link.springer.com/article/10.1007/s10601-021-09322-9), [precision tuning with certificates](https://fm.csl.sri.com/AFM17/AFM17_paper_8.pdf), [abstract interpretation for round-off error, VMCAI 2018](https://shemesh.larc.nasa.gov/fm/papers/VMCAI2018-draft.pdf), [two-phase conditional FP verification, TACAS 2021](https://dlohar.github.io/papers/tacas2021.pdf)) makes floating-point behavior a refinement property rather than a folklore issue.

Adoption: `Float<P, RMode>` types carry precision `P` and rounding mode; refinements may state exact-rounded results or absolute/relative error bounds. `fp-check` uses an SMT bitvector/float solver plus abstract interpretation to prove the bounds, and `precision-tune` searches for the lowest precision satisfying the declared error (reusing `ml-cost-model` below, with proof validation). A global `reproducible_fp` mode forbids target-dependent contraction/FMA rewrites and emits a `Precision` grade in the manifest.

### 18.4 Higher-rank polymorphism and bidirectional elaboration

[Complete and Easy Bidirectional Typechecking for Higher-Rank Polymorphism (ICFP 2013)](https://dl.acm.org/doi/10.1145/2500365.2500582) and the [Bidirectional Typing survey (ACM CSUR 2021)](https://dl.acm.org/doi/10.1145/3450952) give a decidable, predictable elaboration strategy. Our F6/F7 already use bidirectional elaboration; we now adopt higher-rank `∀` with the Dunfield–Krishnaswami ordered-context algorithm, giving agents `rank-n` function arguments without undecidable inference. `higher-rank-elab` is the named pass; all higher-rank terms still elaborate to the same Core.

Surface: `∀ a. T` writes a polymorphic type (`(f : ∀ a. a -> a)` is a rank-2 parameter), `f @T` an explicit type argument, and `fn {a : Type} (x : a) => x` a polymorphic lambda. The core elaborator checks a term against `∀ a. T` by abstracting it over a rigid `a` and instantiates a polymorphic name where a less polymorphic type is expected, so `apply ident`, `apply (fn {a : Type} (x : a) => x)` and a body that uses its parameter at `Int` and `Bool` elaborate, while `apply (fn (x : Int) => x)` is rejected. Code generation specializes each rank-2 function on its polymorphic argument (choices.md C16): `apply ident` becomes `apply%ident`, whose uses of `f` are direct calls of `ident%Int` and `ident%Bool`. `higher-rank-elab` re-runs the ordered-context algorithm on the module's CORE, its type arguments erased, and reports each polymorphic function's rank and type; a body the algorithm refutes is an error.

### 18.5 Guarded recursion and coinduction

[Guarded dependent type theory with coinductive types (TYPES 2015)](https://cs.ioc.ee/types15/abstracts-book/contrib13.pdf) addresses productive infinite structures. HILANG marks corecursive definitions `@[corecursive]` (data whose tails are thunks, such as `SCons : Int -> (Unit -> Seq) -> Seq`): `guard-check` accepts the group only when every reference to it is beneath a constructor, never forced (guardedness). This gives agents productive reactive streams and infinite protocols with termination-like guarantees, complementing `termination_by` for finite recursion.

### 18.6 Speculative execution side-channel safety

Speculation-passing style ([PACMPL 2026](https://dl.acm.org/doi/10.1145/3798222)), [preservation of speculative constant-time by compilation (POPL 2025)](https://dl.acm.org/doi/10.1145/3704880), [SNIP](https://www.tu-braunschweig.de/fileadmin/Redaktionsgruppen/Institute_Fakultaet_1/TCS/vdwall/snip.pdf), [an axiomatic model of speculative attacks (IEEE S&P 2022)](https://store.computer.org/csdl/proceedings-article/sp/2022/131600b415/1FlQMCPr95e), and [formally verified speculation/deoptimization in a JIT (POPL 2021)](https://dl.acm.org/doi/10.1145/3434327) show that ordinary constant-time is insufficient on speculative CPUs.

Adoption: `effect speculative<Leak>` and a speculation-passing IR where every speculative path carries a taint grade. `spec-ct-check` proves speculative noninterference (the POPL 2025 preservation property) for every pass; any pass that would introduce a leak is rejected or must insert fences/retpolines. JIT deoptimization (§14.3 `self-opt-jit`) uses the verified speculation/deopt discipline. This extends `constant_time` (§3.8) to real hardware behavior rather than an idealized model.

### 18.7 Machine-learned cost models under proof discipline

The [survey of compiler autotuning with ML (ACM CSUR 2018)](https://dl.acm.org/doi/10.1145/3197978) and [multi-phase learning for compiler autotuning (TOSEM 2024)](https://dl.acm.org/doi/10.1145/3640330) show ML can predict performance well. Our stance: the ML model is an **advisor, never an authority**. `ml-cost-model` produces candidate unroll factors, inlining decisions, and schedule choices; every candidate still passes the e-graph/SMT validator and grade bounds. The model artifact is hashed into build keys, so an agent changing it changes every affected artifact. A model cannot weaken a proof.

### 18.8 Gradual verification and an independent proof backend

[Gradual program verification (VMCAI 2018)](https://www.cs.cmu.edu/~aldrich/papers/vmcai2018-gradual-verification.pdf) and [Gradual C0: symbolic execution for gradual verification (TOPLAS 2024)](https://dl.acm.org/doi/full/10.1145/3704808) combine gradual typing with real verification. HILANG allows `?` holes in refinements: `gradual-verify` inserts static checks for known parts and boundary checks for unknown parts, with sound blame (§15.1). A fully annotated program is fully statically verified; a partially annotated one is verified where specified and monitored elsewhere — never silently trusted.

As a second independent proof checker, we add an [Isabelle/HOL](https://isabelle.in.tum.de/doc/tutorial.pdf) backend: `isabelle-export` translates the kernel's certificate fragment to Isabelle theories and checks them in CI. Disagreement between the Rust kernel (`crates/hi-kernel`), Z3/cvc5, and Isabelle is a release-blocking bug.

### 18.9 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `sync-clock-check` | `std::embedded` equations | Checks that the synchronous dataflow equations are on consistent clocks and have no instantaneous cycle; a cycle is rejected at the equation that closes it |
| `reactor-schedule` | `std::embedded` reactors | Computes the deterministic static reactor schedule (precedence order, ties by priority then name) and its per-tick time bound |
| `intermittent-checkpoint` | `std::embedded` tasks + energy | Places the fewest checkpoints so that each region fits the capacitor's energy and re-execution after a power failure stays idempotent |
| `fp-check` | `FpSpec` of a Float function | Bounds the rounding error of a real Float function's CORE by interval and error propagation and rejects it when the bound exceeds the specification's tolerance |
| `precision-tune` | `FpSpec` + error bound | Reports the lowest floating-point precision whose error bound meets the specification |
| `higher-rank-elab` | polymorphic functions | Re-runs Dunfield–Krishnaswami bidirectional elaboration on each polymorphic function's CORE with its type arguments erased, re-inferring every instantiation (rank-n parameters included); reports each function's rank and type, and a body the algorithm refutes is an error |
| `guard-check` | `@[corecursive]` functions | Checks that every corecursive call is guarded by a constructor (productivity); an unguarded call is rejected at the call |
| `spec-ct-check` | optimized MIR | Spectre-v1 taint check over the backend's optimized machine IR when a function is `@[spec_ct]`: a secret-dependent load or branch reachable under misspeculation is rejected |
| `ml-cost-model` | `std::codegen` `CostModel` | Lets a learned cost model choose the optimization level; the choice is checked by the backend's translation validation and measured with its interpreter |
| `gradual-verify` | contracts | Reports which contracts the kernel proved statically and which are checked by monitors at the program boundary |
| `isabelle-export` | theorems + definitions | Translates the module's theorems and the definitions they use into Isabelle/HOL theories (`--emit isabelle`) |
| `energy-grade` | `std::embedded` tasks | Reports each task's energy bound |


## 19. Locality, shape, temporal properties, failure semantics, and runtime assurance

This pass brings in parallel-locality languages, shape-dependent arrays, temporal runtime verification, actor/failure models, approximate computing, and explicit assurance shields for agent-produced code.

### 19.1 Global-view parallelism and logical regions

PGAS languages ([ACM CSUR survey](https://dl.acm.org/doi/10.1145/2716320)) expose a partitioned global address space; Chapel [locales](https://chapel-lang.org/docs/language/spec/locales.html) give first-class affinity of data and tasks; Legion's [logical regions](https://legion.stanford.edu/pdfs/sc2012.pdf) and [Regent](https://legion.stanford.edu/pdfs/regent2015.pdf) express locality and independence declaratively.

Adoption: `effect locality<Locale>` and `effect region<R>` for logical regions. A region is a linear capability with an index-space refinement; the compiler proves disjointness of region partitions (reusing `1` tokens and separation logic, §16.1) and schedules tasks near their data. `locality-infer` derives locale annotations from access summaries, and `logical-region-split` partitions regions legally. `Locality` (§13.8) and `Bandwidth` grades become part of the manifest; GPU/NPU/distributed targets (§17.4) use the same region abstraction.

### 19.2 Shape- and rank-dependent array languages

Futhark ([PLDI 2017](https://dl.acm.org/doi/10.1145/3062341.3062354), [size-dependent types, FHPNC 2023](https://futhark-lang.org/publications/fhpnc23.pdf), [towards size-dependent types](http://elsman.com/pdf/array21-final-publ.pdf)), Dex, rank polymorphism, and the [comparison of parallel functional array languages (2025)](https://arxiv.org/abs/2505.08906) show that shapes belong in types.

Adoption: `Vect n` already gives one dimension; we generalize to `Array<Shape, T>` where `Shape` is a refinement-typed vector of naturals. `size-type-infer` derives shape equations from refinements; `rank-infer` expands rank-polymorphic `map`/`reduce` into explicit nested loops. The result feeds `POLY` (§13.1) and `tensor-lower` (§17.9), so shape errors are compile errors and SIMD width is derived from shape rather than guessed.

### 19.3 Temporal logic types and runtime monitors

LTL/TLTL runtime verification ([ACM TOSEM 2011](https://dl.acm.org/doi/10.1145/2000799.2000800)), monitorability ([RV 2023 tutorial](https://havelund.com/Publications/rv-2023-tutorial.pdf)), efficient tiny-system monitors ([TAP 2024](https://link.springer.com/chapter/10.1007/978-3-031-72044-4_1)), and Erlang monitors ([detectEr, μHML](https://www.sciencedirect.com/science/article/abs/pii/S0167642323001132)) provide a formal account of "properties over time".

Adoption: `effect temporal<LTL>` lets agents write formulas such as `◇(ack ∧ ○¬pending)`. `monitorability-check` decides whether the property can be monitored on the observable trace; `ltl-monitor-gen` synthesizes a small automaton that either proves the property at compile time (when all events are statically known) or emits an instrumented monitor for freestanding deployment. Monitors themselves are compiled HILANG functions with proofs, so they cannot become a trusted hole.

### 19.4 Actor supervision, failure, and safe live upgrade

Erlang/OTP's [supervisor behaviour](https://www.erlang.org/doc/system/sup_princ.html), runtime-monitoring suites for Erlang ([RV-CuBES 2017](https://2www.easychair.org/publications/paper/cSzb/open)), the recent [evidence-driven redesign of OTP-style fault tolerance (2026)](https://arxiv.org/html/2610.34521v1), and work on [safe dynamic software update](http://publikacio.uni-eszterhazy.hu/7711/1/AMI_58_from9to19.pdf) and [systematic DSU safety testing](https://www.computer.org/csdl/journal/ts/2012/06/tts2012061340/13rRUytWFaR) give a typed failure model.

Adoption: `effect supervise<Policy>` with restart policies; `FailureBudget` grade; `effect upgrade<OldInterface,NewInterface>` for hot code replacement. A live update is admitted only when the compiler proves an interface refinement (old behavior is covered by new behavior) and a quiescence condition based on linear sessions; `dsu-check` performs the proof. Untrusted code still cannot upgrade anything: upgrades require a capability.

### 19.5 Approximate computing with explicit quality grades

Approximate computing research — [ACCEPT (programmer-guided compiler framework)](https://dada.cs.washington.edu/research/tr/2015/01/UW-CSE-15-01-01.pdf), [quality monitoring/debugging (ASPLOS 2015)](https://www.cs.cornell.edu/~asampson/media/papers/approxdebug-asplos2015.pdf), [Rumba online quality management](https://cccp.eecs.umich.edu/papers/dskhudia-isca15.pdf), [verifying quantitative reliability on unreliable hardware (RELY 2013)](http://people.csail.mit.edu/misailo/papers/rely13.pdf), [verifying approximate parallel programs](https://vimuth.github.io/papers/parallely.pdf), and the [2023 survey](https://arxiv.org/html/2307.11124v2) — makes "approximately correct" a spec rather than an accident.

Adoption: `effect approx<QoS>` with an `Error ≤ ε` grade and a `Confidence` grade. `approx-error-verify` proves the statistical error bound using the FP refinements (§18.3) and Rely-style reliability logic; `qos-monitor-gen` emits runtime checks that degrade or trap when quality falls below spec. Because all approximation is declared, the optimizer may trade accuracy for speed only where the agent explicitly allowed it.

### 19.6 Assurance shields for agent-produced code

An assurance shield is a synthesized runtime monitor that blocks unsafe actions before they occur. Drawing on the gradual-verification and runtime-assurance ideas above, HILANG adds `effect shield<Spec>`: the compiler derives a shield from the same specification used for static verification, proves the shield sound (it only blocks executions that violate `Spec`), and places enforcement points at effect boundaries. `shield-gen` and `shield-verify` implement this; for fully verified code the shield erases to nothing, but for partially specified agent output it is the last line of defense. This is the runtime counterpart of PCC/TAL (§16.2): the binary either proves it is safe or carries a monitor that enforces safety.

### 19.7 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `locality-infer` | access summaries + target topology | Assigns locales and data affinity with `Locality` grades |
| `logical-region-split` | region index-space refinements | Proves disjoint partitions and emits region tasks |
| `size-type-infer` | `Array<Shape,T>` refinements | Derives shape equations and rejects shape mismatches |
| `rank-infer` | rank-polymorphic combinators | Expands to explicit loops with shape proofs |
| `monitorability-check` | LTL formulas + observable events | Decides whether runtime monitoring is possible |
| `ltl-monitor-gen` | monitorable formulas | Synthesizes a proved automaton/monitor |
| `supervisor-lower` | `supervise<Policy>` | Emits restart/failure handling with `FailureBudget` checks |
| `dsu-check` | `upgrade<Old,New>` + sessions | Proves interface refinement and quiescence |
| `approx-error-verify` | `approx<QoS>` + FP refinements | Proves statistical error/reliability bounds |
| `qos-monitor-gen` | QoS specs | Emits runtime quality monitors |
| `shield-gen` | `shield<Spec>` | Derives enforcement points from the specification |
| `shield-verify` | generated shield | Proves the shield blocks only violating executions |

On HILANG these passes read typed programs, not strings. Properties are `std::temporal` `Formula e` constructor trees over one of the program's own data types (its constructors without arguments are the alphabet), stated with `perform property(name, f)` under the effect `Temporal<e>`; runs are `List e`. `ltl-monitor-gen` and `shield-gen` add `name_monitor (s : Int) (e : E) : Int` and `name_shield (s : Int) (e : E) : Bool` to the module (kernel re-admitted); `monitorability-check` and `shield-verify` reject at the formula. Shapes are inferred from the program's matrix code: `matrix_new r c` with literal, constant or Int-parameter dimensions, `matrix_mul`, `matrix_add`, `matrix_transpose` and the `std::shape` reductions; `size-type-infer` rejects a product or sum whose dimensions cannot agree, or a constant index outside a constant dimension, at the operation, and `rank-infer` replaces `reduceAxis k m` with a constant axis by the loop nest `sumCols`/`sumRows`. `logical-region-split` proves the `std::shape` `Partition`s disjoint tilings, `locality-infer` reports placements. `supervisor-lower` adds each `std::resilience` `Supervisor`'s restart policy (`s_restarts s_escalates s_inWindow`), `qos-monitor-gen` the QoS monitor (`d_qosWithin d_qosAlarm`); `dsu-check` checks every `@[upgrade(old)]` function against old's type and rejects an update point (`perform upgrade(())`) reachable from old; `approx-error-verify` composes the stages exactly in parts per million.



## 20. Supply chain integrity, additional targets, core transformations, and specialized assurance

This final research pass covers build provenance standards, the Wasm/eBPF targets, the typed lowering transformations that make higher-order code first-order, compiler-generated diversity, verified cryptography, differential-privacy types, and fault-injection testing.

### 20.1 Build provenance and supply-chain integrity

SLSA 1.1 [provenance](https://slsa.dev/spec/v1.1/provenance) defines an attestation tying artifacts to a `buildDefinition`; [in-toto/Sigstore bundles](https://docs.sigstore.dev/about/bundle) give a signed envelope format; [slsa-verifier](https://github.com/slsa-framework/slsa-verifier) verifies provenance. Since our build is already hash-keyed and hermetic (§6.2), producing strong provenance is nearly free.

Adoption: `hibuild` emits SLSA-style provenance per artifact containing the action hash, all input/CAS digests, compiler/solver/LLVM/Z3/cvc5 hashes, target triple, and environment; `provenance-emit` signs via Sigstore-compatible tooling when requested. `himanifest verify` checks provenance and the TAL/PCC chain (§16.2) together. `hiprov` is the provenance inspection tool. An agent cannot silently change a tool version or solver without invalidating the attestation.

### 20.2 Additional targets: WebAssembly and eBPF

The WebAssembly [core spec includes reference types](https://www.w3.org/TR/wasm-core-2), and Wasmtime supports [GC](https://bytecodealliance.org/articles/wasmtime-27.0) and exceptions, but HILANG deliberately does **not** emit WasmGC-managed heaps. The [component-model GC caveat](https://github.com/WebAssembly/component-model/issues/525) is honored by keeping all component ABI data in linear memory: reference types are used only for opaque host handles, never as a managed heap.

Adoption: add targets `wasm32-wasi`, `wasm64-wasi` (with WASI 0.2/0.3) and `bpfel-unknown-none` (eBPF). For these virtual instruction sets the triple is the machine: the engine's feature set (Wasm SIMD128; the kernel's eBPF instruction set) is fixed by the target, so they take no `--target-cpu`. `wasm-lower` emits core Wasm using linear memory and explicit linear drops only; no WasmGC heap, no GC opcodes, and no runtime collector are linked in. `ebpf-lower` emits code satisfying the [eBPF verifier's](https://docs.ebpf.io/linux/concepts/verifier) bounded-loop and register constraints: totality (A2) already guarantees termination, so no unbounded loops exist; unbounded memory access is rejected by refinement. Both targets share the same manifest and proof chain.

Record/replay tooling is strengthened by [Wasm-R3 record-reduce-replay](https://arxiv.org/html/2409.00708v1) and [execution-aware program reduction](https://arxiv.org/html/2506.07834v2): when a counterexample is found, `record-replay-instrument` emits a deterministic trace and minimizes the reproducer automatically, feeding both DAP (§6.5) and `hitest`.

### 20.3 Typed lowering: ANF, CPS, closure conversion, defunctionalization

High-level Core has lambdas and effects; MIR is first-order. The bridge is classic, type-preserving compiler theory: A-normal form ([PACMPL 2024 formal account](https://dl.acm.org/doi/full/10.1145/3689717)), CPS ([Flanagan et al.](https://users.soe.ucsc.edu/~cormac/papers/best-pldi.pdf), [Kennedy's CPS-based IRs](https://www.ccs.neu.edu/home/shivers/cs6983/papers/compilingwithcontinuationscontinued.pdf)), type-preserving [closure conversion (Pottier)](http://cambium.inria.fr/~fpottier/mpri/cours04.pdf) with the [space-safety result](https://dl.acm.org/doi/10.1145/3341687), [defunctionalization (Reynolds; Danvy–Nielsen)](https://www.brics.dk/RS/01/23/BRICS-RS-01-23.pdf), and CPS/ANF translations for dependent types ([IFL 2024](https://dl.acm.org/doi/full/10.1145/3723325.3723341)).

Adoption: insert typed stages `ANF -> CPS -> CLOS -> FIRST` between `GRD` and `MIR`. `anf-convert` makes evaluation order explicit (essential because effects are ordered by rows); `cps-convert` hands control to effect handlers with explicit continuations; `closure-convert` is type-preserving and space-safe so captured linear tokens retain their multiplicity; `defunctionalize` removes remaining higher-order calls, turning indirect calls into tagged first-order dispatch that LLVM/Cranelift devirtualization (§17) can handle. Every stage is typed, so `tal-check` (§16.2) verifies the whole chain.

### 20.4 Compiler-generated software diversity

[Compiler-generated software diversity](https://link.springer.com/chapter/10.1007/978-1-4614-0977-9_4) and [principled composition of function variants (2023)](https://dl.acm.org/doi/fullHtml/10.1145/3551349.3559553) show that producing multiple equivalent implementations raises the cost of exploitation.

Adoption: `effect diverse<N>` requests `N` variants of a function (different register allocation, branch layout, equivalent instruction sequences from the e-graph). `variant-gen` produces them from *provably equivalent* e-graph extractions; a runtime selector switches variants at effect boundaries. Diversity never weakens correctness: every variant carries the same `ReflCert` and the same grades, and a `Diversity` grade reports code-size cost.

### 20.5 Verified cryptography as a first-class mode

Jasmin ([CCS 2017](https://dl.acm.org/doi/10.1145/3133956.3134078), [docs](https://jasmin-lang.readthedocs.io/)), EasyCrypt ([recent deductive/circuit combination, 2025](https://eprint.iacr.org/2025/1607.pdf)), [HACL* (F* verified crypto)](https://github.com/hacl-star/hacl-star), and the [last-mile high-assurance implementations (IEEE S&P 2020)](https://store.computer.org/csdl/proceedings-article/sp/2020/349700a567/1j2LfNRgS0U) provide a model for crypto code that is both fast and proved.

Adoption: a `crypto` compilation mode restricts the rewrite set to constant-time/speculative-constant-time-safe rules (reusing `spec-ct-check`, §18.6), requires functional-correctness and side-channel proofs for crypto primitives, and emits Jasmin-like assembly-level proofs through `tal-check`. Agents writing cryptographic code get a mode where an unsafe rewrite is impossible rather than merely linted.

### 20.6 Differential privacy types

Fuzz's [linear dependent types for differential privacy (POPL 2013)](https://dl.acm.org/doi/10.1145/2429069.2429113), [contextual linear types (TOPLAS 2023)](https://dl.acm.org/doi/10.1145/3589207), [Duet (PACMPL 2020)](https://dl.acm.org/doi/10.1145/3360598), [L^p sensitivity types (FSCD 2024)](https://drops.dagstuhl.de/storage/00lipics/lipics-vol299-fscd2024/LIPIcs.FSCD.2024.12/LIPIcs.FSCD.2024.12.pdf), and [Bunched Fuzz for vector metrics](https://arxiv.org/html/2202.01901v2) show privacy can be a type.

Adoption: `effect dp<ε, Metric>` with a `Sensitivity` grade. QTT `1` tokens track how many times a private record may be used; `dp-sensitivity-check` computes the sensitivity via AARA (§16.5) and L^p metric typing, and composes ε under sequential/parallel composition. This integrates with `fhe`/`mpc` (§17.6): privacy is declared once and enforced across all backends.

### 20.7 Fault injection as a checked effect

To test failure paths without weakening totality: `effect inject<Fault>` with `FailureBudget`. `inject` sites are generated only where the supervisor (§19.4) or shield (§19.6) declares a recovery policy; the compiler proves that injected faults cannot escape to an unhandled state and grades the number of possible injections. This turns fault-injection testing from an ad-hoc harness into a verified effect.

### 20.8 New passes, tool, and audit update

On HILANG the typed lowering is the compiler's own: effects are lowered by evidence passing (choices.md C17) and closures by defunctionalization in CORE, so no separate CPS or closure IR is built (a CPS IR would allocate a continuation per call where evidence passing resolves the clause at compile time). `anf-convert` re-admits its A-normal form through the kernel; `cps-convert`, `closure-convert` and `defunctionalize` certify the compiler's lowering of the module and run its entry through the lowered chain against its CORE. The other passes read declarations: `@[diverse(n)]` asks for variants, `@[wasm]` and `@[ebpf]` for the virtual targets' images, `@[provenance]` and `@[material("std::m", "digest")]` for the provenance statement and its pinned library digests, `@[crypto(spec)]` with `@[secret(x)]` for the crypto mode, and the library structures `std::replay::Recording` (inputs and a failure predicate) and `std::privacy::Budget` (records, releases with their queries, sensitivities and ε, and the budget) for replay minimization and privacy accounting.

| Pass | Consumes | Transformation |
|---|---|---|
| `provenance-emit` | module CORE + resolved library | Produces an unsigned in-toto/SLSA v1 statement in a DSSE envelope whose subject is the module's CORE digest and whose dependencies are the library modules it resolved, verified before it is emitted (`--emit provenance`) |
| `provenance-verify` | `@[material(module, digest)]` | Verifies every pinned library module digest against the module the toolchain resolves; a mismatch is rejected at the pinning declaration |
| `wasm-lower` | `@[wasm]` module | Compiles the module for wasm32 with the native backend twice (byte-identical) and validates it against the core binary format and the HILANG contract: sections in order and in bounds, no GC types, exactly one linear memory, one body per function (`--emit wasm`) |
| `ebpf-lower` | `@[ebpf]` module | Compiles the module for eBPF twice (byte-identical) and performs the kernel verifier's structural and data-flow checks: defined opcodes and registers, r10 never written, jumps and calls inside the program, every register written before it is read, r0 set at every exit, stack accesses within 512 bytes; loops are bounded because the code is total (`--emit ebpf`) |
| `record-replay-instrument` | `std::replay` recordings | Replays each recorded failing run twice (deterministic), minimizes it to a 1-minimal reproducer with ddmin, and adds `<recording>_reproducer` to the module |
| `anf-convert` | effectful functions | Names every effectful operand (the order of effect-free operands is unobservable), checks the result is in A-normal form, and has the kernel re-admit the module |
| `cps-convert` | handlers + entry | Certifies the compiler's effect lowering (evidence passing, choices.md C17) from the entry: no handle or resume remains, every remaining perform is a native operation; reports the specialized functions and the continuations non-tail-resumptive clauses need |
| `closure-convert` | higher-order code | Certifies the compiler's closure conversion: every λ becomes a constructor capturing exactly its free run-time variables (space-safe), linear captures reported |
| `defunctionalize` | closures | Certifies the compiler's defunctionalization: the output is first order, each apply function dispatches over its closure constructors, and the entry run through the lowered chain on the backend's interpreter computes what its CORE computes |
| `variant-gen` | `@[diverse(n)]` functions | Adds n variants of the function with the operands of commutative operations exchanged, each with a theorem `f_vk_equiv` stating it equals f, proved by the kernel |
| `crypto-verify` | `@[crypto]` + `@[secret]` functions | Rejects a secret-dependent branch, array index, variable-time division or call to a non-crypto function, and with `@[crypto(spec)]` requires a kernel-proved theorem equating the function with its reference implementation |
| `dp-sensitivity-check` | `std::privacy` budgets | Composes the releases' ε sequentially against the budget and checks each declared L1 sensitivity by evaluating the query on every neighbouring dataset; reports the Laplace scales |


## 21. Structured concurrency, model-code agreement, CFI, and typed tables

This pass adds the last stack-level concerns: task-tree concurrency with cancellation, TLA+-style specifications checked against code, proof-derived control-flow integrity, and typed tabular/dataframe programming.

### 21.1 Structured concurrency and graded cancellation

[Structured Concurrency: A Review (ICPP Workshops 2022)](https://dl.acm.org/doi/10.1145/3547276.3548519) frames the core rule: child tasks must not outlive their parent scope. Swift expresses this as [async-let and task groups with automatic cancellation and priority propagation](https://docs.swift.org/latest/documentation/the-swift-programming-language/concurrency/); Kotlin uses [coroutine scopes and structured concurrency](https://kotlinlang.org/docs/coroutines-basics.html) with [cancellation and timeouts](https://kotlinlang.org/docs/coroutines-cancellation.html).

Adoption: `effect structured<Scope>` with `spawn`, `join`, `cancel`, and `taskLocal` operations. A scope is a linear capability: every spawned task receives a child token; the type system proves all children are joined or cancelled before the scope exits. Cancellation is an effect with a `Time`/`FailureBudget` grade, so an agent must declare cancellation handling. `structured-lower` emits a task tree with static join points; `cancel-check` proves no task observes a cancelled resource without an `exn<Cancelled>` handler; `priority-propagate` carries priority grades across the tree; `task-local-lower` compiles task-local values into scoped linear storage.

### 21.2 Model-code agreement: TLA+, model checking, trace validation

TLA+ and PlusCal ([Lamport's PlusCal manual](https://lamport.azurewebsites.net/tla/p-manual.pdf)) specify distributed algorithms; work on [compiling distributed specifications into implementations](https://www.cs.ubc.ca/~bestchai/theses/renato-costa-msc-thesis-extended-2019.pdf), [validating traces against TLA+ specs](https://link.springer.com/chapter/10.1007/978-3-031-77382-2_8), [multi-grained specifications to close the model-code gap](https://arxiv.org/html/2409.14301v3), and [bridging TLA+ designs with implementations](https://conf.tlapl.us/2024/FinnHackett-PromisesAndChallengesInBridgingTLAPlusDesignsWithImplementations.pdf) shows the gap is real and manageable.

Adoption: `effect tla<Spec>` attaches a temporal specification to a module. `himodel` runs bounded explicit-state model checking plus SMT invariants on the spec; `model-code-refine` proves a refinement mapping from implementation states/events to spec states/actions; `trace-validate` checks recorded execution traces (from §20.2 record/replay) against the spec at runtime in `hitest`. This connects directly to `temporal<LTL>` (§19.3) and `consensus<Protocol>` (§17.3): one formal model, checked statically where possible and against traces where necessary.

### 21.3 Proof-derived control-flow integrity

Forward-edge CFI in [GCC/LLVM (Tice et al., USENIX Security 2014)](https://www.usenix.org/system/files/conference/usenixsecurity14/sec14-paper-tice.pdf), hardware-assisted [FineIBT (RAID 2023)](https://dl.acm.org/doi/fullHtml/10.1145/3607199.3607219), the [SoK on CFI effectiveness (WOOT 2024)](https://www.usenix.org/system/files/woot24-becker.pdf), and the cautionary [Control Jujutsu (CCS 2015)](https://people.csail.mit.edu/fanl/papers/jujutsu-ccs15.pdf) show that CFI must be precise and proven, not a coarse label check.

Adoption: because `defunctionalize` (§20.3) turns indirect calls into tagged first-order dispatch, the compiler knows the exact target set for every indirect transfer. `cfi-derive` computes that set from the typed IR and proves it sound against the e-graph-extracted code; `cfi-instrument` emits the minimum necessary checks (CET IBT/BTI, shadow stack, or software guards) with a `CFICoverage` grade in the manifest. CFI becomes a theorem derived from types rather than a bolted-on mitigation, and is verified by `tal-check` (§16.2).

### 21.4 Typed tables and dataframes

The [Types for Tables benchmark (B2T2, Programming Journal 2022)](https://programming-journal.org/2022/6/8), [dependently typed tables (Brown)](https://cs.brown.edu/media/filer_public/b8/d7/b8d70bb1-9c0e-467f-aec6-aaf42019f169/rotellajoseph.pdf), [infix-extensible record types for tabular data](https://dl.acm.org/doi/pdf/10.1145/3609027.3609406), [Lively Typed Tables (OOPSLA 2026)](https://hazel.org/papers/hazel-lab-oopsla2026.pdf), and [MojoFrame](https://arxiv.org/html/2505.04080v1) define what table types should guarantee.

Adoption: `effect table<Schema>` where `Schema` is a row of named columns with refinements. `table-schema-infer` derives schemas from literals and operations; `table-op-typecheck` types select/project/join/group-by/aggregate with precise output schemas; `dataframe-fuse` combines table pipelines using the fusion machinery (§15.2) and tensor lowering (§17.9). Migration from one schema to another requires a proved row transformation, reusing `row-subtyping` (§16.9). This unifies SQL-style `query<Schema>` (§17.4) and in-memory dataframes under one typed abstraction.

### 21.5 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `structured-lower` | `structured<Scope>` task tree | Emits static join points and scoped child tokens |
| `cancel-check` | cancellation effects + handlers | Proves no unhandled cancellation reaches a resource |
| `priority-propagate` | priority grades | Carries task priority through the tree with proofs |
| `task-local-lower` | task-local declarations | Lowers to scoped linear storage |
| `tla-model-check` | `tla<Spec>` | Bounded state exploration + SMT invariant checking |
| `model-code-refine` | implementation + spec | Proves refinement mapping from code states to spec states |
| `trace-validate` | recorded traces + spec | Validates runtime traces in `hitest` |
| `cfi-derive` | defunctionalized dispatch | Computes/proves exact indirect-call target sets |
| `cfi-instrument` | target sets + target features | Emits minimal CFI checks with coverage grade |
| `table-schema-infer` | table literals/ops | Infers refined column schemas |
| `table-op-typecheck` | table operations | Proves precise output schemas for all relational ops |
| `dataframe-fuse` | table pipelines | Rewrites `sumBy`/`project` of a `select` into the one-pass `selectSumBy`/`selectProject` that std::table proves equal (transform) |


## 22. Secure compilation, verified formats, declarative solving, rewriting, and verified drivers

This pass adds the remaining research threads: secure compilation beyond correctness, provably safe binary parsers, functional-logic/constraint solving, rewriting-logic semantics, and formally verified device drivers.

### 22.1 Secure compilation and full abstraction

Compiler correctness preserves behavior; **secure compilation** additionally preserves the security properties of source programs against adversarial contexts. The [Patrignani et al. survey (ACM CSUR)](https://dl.acm.org/doi/10.1145/3280984), [Dagstuhl secure-compilation report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume11/issue10/21481/DagRep.11.10.173/DagRep.11.10.173.pdf), [robust property preservation beyond full abstraction (CSF 2019)](https://store.computer.org/csdl/proceedings-article/csf/2019/140700a256/1d5kHDb2xJm), [trace-relating compiler correctness](https://pmc.ncbi.nlm.nih.gov/articles/PMC7702255), and [modular fully abstract compilation (CSF 2016)](https://store.computer.org/csdl/proceedings-article/csf/2016/2607a017/12OmNzTH0Jx) define the criteria.

Adoption: a `secure` compilation mode adds `contextual-eq-check` and `capability-boundary-check`: proofs that target-level contexts cannot distinguish source-level contextual equivalents, and that capabilities (§3.8) do not leak across trust boundaries. This strengthens PCC/TAL (§16.2) from "the code is safe" to "the compiled code is no less safe than the source, even against adversarial linking". `secure-compile-verify` emits the full-abstraction/robust-preservation evidence into the manifest, and `hisecure` explores the proof obligations.

### 22.2 Verified parsers and binary formats

EverParse ([USENIX Security 2019 paper](https://www.usenix.org/system/files/sec19-ramananandro_0.pdf), [project](https://github.com/project-everest/everparse), [manual](https://project-everest.github.io/everparse/index.html), [PLDI 2022 attack-surface paper](https://dl.acm.org/doi/10.1145/3519939.3523708)) generates verified zero-copy parsers from format specifications; [separation-logic-based parsing for CBOR/CDDL/COSE (2025)](https://arxiv.org/html/2505.17335v2) extends the approach.

Adoption: `effect parse<Format>` where `Format` is a declarative binary-format description. `parser-gen` emits a zero-copy parser and serializer from one specification; `parser-inverse-verify` proves `parse ∘ serialize = id` on well-formed inputs and total defined behavior otherwise; `format-zero-copy` ensures parsing produces slices/linear views rather than copies. Formats integrate with table schemas (§21.4), zero-copy I/O (§13.5), and session payloads (§3.2), so network packets are parsed once into typed linear views.

### 22.3 Functional-logic and constraint programming

Functional logic languages such as Curry ([Hanus, "From Theory to Curry"](https://www.michaelhanus.de/papers/GanzingerFestschrift.pdf), [declarative multi-paradigm tutorial](https://ceur-ws.org/Vol-1335/wflp2014_tutorial.pdf)), finite-domain integration ([KiCS2](https://ceur-ws.org/Vol-1129/paper47.pdf)), [constraint handling rules](https://arxiv.org/pdf/0906.4474), and [constraint functional logic programming](https://www.cambridge.org/core/journals/theory-and-practice-of-logic-programming/article/abs/constraint-functional-logic-programming-over-finite-domains/BFFD582A8305F4EE31DCF8EF849FE069) combine functional evaluation with nondeterministic search.

Adoption: `effect solve<Constraint>` with deterministic search semantics (fair enumeration ordered by a graded search budget). The compiler lowers constraints to SMT/cvc5 SyGuS calls (§13.7) or to a native CLP(FD) engine; `solve-lower` and `search-grade` make nondeterminism explicit and bounded. Because totality is mandatory, every search has a declared budget; exhausted budgets produce a defined `NoSolution` effect rather than divergence. This gives agents a declarative problem-solving construct that stays compatible with the rest of the proof system.

### 22.4 Rewriting logic and theorem-prover-style rewriting

Maude's [rewriting logic and module algebra](https://maude.lcc.uma.es/maude30-manual-html/maude-manualch1.html) treats rewriting as a logical semantics. HILANG already uses e-graphs (§4.5); we now expose rewriting as a language feature: `rewrite R : LHS => RHS if φ` declarations must pass `rewrite-termination-check` (a measure decreases) and `rewrite-confluence-check` (critical pairs join, discharged by SMT), after which they enter the law set for both the proof kernel and the optimizer. This removes the distinction between "laws for proving" and "rules for optimizing" — they are the same checked objects.

### 22.5 Verified device drivers

Verified driver work — [Pancake drivers (2025)](https://arxiv.org/html/2501.08249v2), [verified ZynqMP DMA driver in concurrent separation logic (seL4 Summit 2025)](https://sel4.org/Summit/2025/slides/verified-zynqmp.pdf), [seL4 SDDF/CN verification (2026)](https://sel4.systems/Summit/2026/slides/verifying-sel4.pdf), [Ironclad (via Pancake's related work)](https://arxiv.org/html/2501.08249), and [seL4's architecture proofs](https://sel4.systems/Verification/proofs.html) — shows that performant drivers can be proved.

Adoption: `effect driver<Device>` requires a `cap<MMIO>` plus a device-protocol refinement. `device-protocol-check` verifies every MMIO access sequence against the device spec; `driver-verify` uses the separation-logic machinery (§16.1) to prove isolation from the rest of the system; `driver` code is compiled with the same optimization pipeline and validated for performance parity (§8.4). Freestanding targets (§5.3) can thus ship drivers that are provably correct *and* fast.

### 22.6 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `secure-compile-verify` | `@[component]` traces | Runs every component against every context of its family before and after the compiler's chain (mid-end, A-normal form) and requires identical traces (full abstraction) |
| `contextual-eq-check` | `@[equivalent(x)]` claims | Decides a claimed contextual equivalence by running both components in every context of the family; a context that distinguishes them is reported |
| `capability-boundary-check` | `cap<…>` arguments + `Boundary` | Rejects passing a capability between `@[domain]`s that a declared `Boundary` separates |
| `parser-gen` | `parse<Format>` spec | Generates each std::grammar `Format`'s parser and printer as HILANG code with the kernel-proved round trip `<f>_roundtrip` (parse ∘ print = id) and replaces `parseFormat f` by the generated parser (transform) |
| `parser-inverse-verify` | generated parser/serializer | Proves inverse laws and total defined behavior |
| `format-zero-copy` | format + linear buffers | Eliminates intermediate copies; proves slice validity |
| `solve-lower` | `solve<Constraint>` | Lowers to SMT/SyGuS or native CLP(FD) engine |
| `search-grade` | search budget | Computes/ reports bounded nondeterminism grade |
| `rewrite-termination-check` | rewrite rules | Proves a decreasing measure |
| `rewrite-confluence-check` | rewrite rules | Proves critical pairs join |
| `device-protocol-check` | `std::driver` device + accesses | Checks the driver's MMIO accesses against the device's register protocol (a state machine); an access the current state does not accept is rejected at the access |
| `driver-verify` | `std::driver` driver | Checks every access stays inside the device's register window and that the driver leaves the device in its goal state |


## 23. Backend algorithms, causal programming, and certified neural components

This pass completes the backend algorithm story (register allocation, scheduling, linking) and adds two advanced application domains: causal/probabilistic programming and verified neural-network components.

### 23.1 Register allocation and instruction scheduling

Graph coloring is the classic model; PBQP handles irregular register files better. See [nearly optimal PBQP allocation (JMLC 2006)](https://link.springer.com/chapter/10.1007/11860990_21), LLVM's [PBQP allocator](https://www.llvm.org/docs/doxygen/RegAllocPBQP_8cpp_source.html), the [survey on combinatorial register allocation and instruction scheduling (2014)](https://arxiv.org/pdf/1409.7628v1), [analysis of LLVM allocators](https://ieeexplore.ieee.org/document/6694089), and ML-guided approaches ([CGO 2022 PBQP+DRL](https://dl.acm.org/doi/10.1109/CGO53902.2022.9741272), [RL4ReAl](https://arxiv.org/html/2204.02013)).

Adoption: `pbqp-regalloc` is the default for targets with irregular register files (notably dense linear-register allocations on bare metal); `scheduler-combinatorial` solves instruction scheduling and allocation jointly when the `Cost` grade demands it. RL suggestions (§18.7) are used only to seed the PBQP reduction order and are validated by the cost model and SMT; they cannot change correctness. The `RegPressure` grade feeds allocator choice, and the whole decision is recorded in the manifest.

### 23.2 Linking at scale: the mold approach

[mold: A Massively Parallel Linker (2026)](https://arxiv.org/html/2608.23228v1) demonstrates that ELF linking can be parallelized massively. Our `crates/hi-codegen/src/link.rs` linker adopts the same principle: `mold-link` performs section scanning, symbol resolution, and relocation processing in parallel over immutable hashed inputs, then emits a deterministic ELF by sorting all outputs by hash. `bisection-link-verify` re-checks that a linked binary's TAL/PCC chain and provenance (§20.1) still validate after layout transformations. This makes large builds fast without sacrificing reproducibility.

### 23.3 Causal and counterfactual probabilistic programming

Whittemore ([Why 2019](https://why19.causalai.net/papers/brule-why19.pdf), [arXiv](https://arxiv.org/html/1812.11918v1)), ChiRho ([project](https://github.com/BasisResearch/chirho)), OmegaC ([A language for counterfactual generative models](https://www.zenna.org/publications/causal.pdf)), [typed abstractions for causal probabilistic programming (2026)](https://www.cl.cam.ac.uk/~jdy22/papers/typed-abstractions-for-causal-probabilistic-programming.pdf), and work on [causal identification/completeness](https://proceedings.neurips.cc//paper_files/paper/2022/file/17a9ab4190289f0e1504bbb98d1d111a-Paper-Conference.pdf) give a typed account of interventions.

Adoption: `effect causal<SCM>` extends `prob<Dist>` (§15.8) with `do`, `observe`, and `counterfactual` operations. `scm-typecheck` checks the structural causal model's graph and parameter refinements; `causal-do-transform` implements Pearl-style do-calculus rewrites as checked transformations; `counterfactual-check` proves twinning/counterfactual transformations preserve the model's semantics. Grades include `InterventionCost` and `IdentificationConfidence`. Agents can write causal queries with the same proof discipline as everything else.

As implemented, a structural causal model is a `std::dist` model with one intervention parameter `(doX : Option Int)` whose draws are independent exogenous noises and whose treatment is bound by `mechanism doX e`. `scm-typecheck` rejects a draw that reads another variable; `causal-do-transform` identifies each interventional inference site (`handle enumerate with f (m (Some x))`) by the back-door adjustment over the treatment's confounding noises, checks it exactly against running the model under the intervention, and replaces the site by the constant; `counterfactual-check` checks `@[counterfactual(x, y, lo, hi)]` by abduction, action and prediction.

### 23.4 Certified neural-network components

Neural-network verification ([abstract domains for certification, PACMPL 2019](https://dl.acm.org/doi/10.1145/3290354), [CEGAR-based scalable verification, TOSEM 2024](https://dl.acm.org/doi/10.1145/3644387), [review of abstraction methods, TECS 2023](https://dl.acm.org/doi/10.1145/3617508), [critical assessment, JMLR 2024](https://jmlr.org/papers/v25/23-0119.html), [a Dafny-verified robustness certifier (2025)](https://link.springer.com/chapter/10.1007/978-3-031-98679-6_15)) treats robustness as a formal property.

Adoption: `effect nn<Spec>` attaches an input-region/robustness specification to a neural component. `nn-abstract-verify` uses the abstract domain (intervals + floating-point polyhedra, reusing `fp-check`) to prove the property; `nn-cegar` refines abstractions with counterexamples from `symexec` (§16.6); `robustness-grade` and `nn-cert-emit` record a machine-checkable certificate in the manifest. Neural components are ordinary HILANG modules: their weights are linear/constant data, their inference is effectful, and their robustness is a theorem — not a test report. `hinet` is the verification exploration tool.

As implemented, networks are `std::nn` code (`Dense`/`Relu` layers over Ints in thousandths, truncating division) and claims are `Robustness` constants over the network the program runs. `nn-abstract-verify` propagates zonotopes (one more symbol per truncation and unstable ReLU); `nn-cegar` adds counterexample search and bisection over integer boxes; `robustness-grade` bisects the certified radius; `nn-cert-emit` records the certified statement.

### 23.5 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `pbqp-regalloc` | interference + register constraints | Solves allocation with PBQP; respects `RegPressure` grade |
| `scheduler-combinatorial` | backend scheduling regions | Solves each scheduling region of the compiled program exactly and checks that the backend's list schedule is legal and no better than the optimum |
| `mold-link` | backend object | Links the module's real object through the toolchain's linker, applies the relocations in parallel and requires a byte-identical image, linking twice for determinism |
| `bisection-link-verify` | linked ELF | Re-validates after layout that every function's code, the manifest note and the build ID survive linking, bisecting to the first function that does not |
| `scm-typecheck` | `causal<SCM>` | Checks causal graph and parameter refinements |
| `causal-do-transform` | do-expressions | Applies checked do-calculus rewrites |
| `counterfactual-check` | twinning transformations | Proves counterfactual semantics preservation |
| `nn-abstract-verify` | `nn<Spec>` + interval/polyhedra domain | Proves robustness over input regions |
| `nn-cegar` | abstract counterexample | Refines abstraction until proof or failure |
| `robustness-grade` | verified/network spec | Computes/report robustness grade |
| `nn-cert-emit` | verification proof | Emits certificate into the manifest |
| `rl-suggest-validate` | `std::codegen` `SchedPolicy` | Validates a learned scheduling policy's suggestions against the dependences and the cost model |


## 24. Sealed-world systems, bootstrapping, feature variability, and verified concurrency

This pass fills the remaining systems-level gaps: unikernel targets, full-source bootstrapping of the toolchain, type-safe feature/product-line configuration, and compiler correctness for concurrent programs.

### 24.1 Unikernels and library operating systems

MirageOS ([project](https://mirage.io/), [OCaml library OS](https://github.com/mirage/mirage), [ACM Queue article](https://queue.acm.org/detail.cfm?id=2566628)) compiles an application and its OS components into a single sealed, specialized VM; [Unikraft](https://www.unikraft.org/) and its [modular architecture](https://unikraft.org/docs/internals/architecture) apply the same idea with fine-grained components ([USENIX ;login:](https://www.usenix.org/publications/loginonline/unikraft-and-coming-age-unikernels)). The core principle is a **closed world** visible at compile time.

Adoption: `target unikernel` is a first-class target class. `#target x86_64-unknown-unikernel` (and arm/riscv variants) links the application, drivers, and a minimal scheduler into one ELF boot image with no dynamic linking, no ambient syscalls, and no unlinked code. `sealed-world-verify` proves that every capability and effect handler in the image has a definition; `system-call-erase` removes any residual syscall stubs; `image-emit` produces the bootable image plus manifest. This is the extreme form of our existing freestanding mode (§5.3) and composes with `driver<Device>` (§22.5) and `sfi<LFI>` (§15.6).

### 24.2 Full-source bootstrapping of the toolchain

[Bootstrappable builds (GNU Mes manual)](https://doc.guix.gnu.org/mes/latest/en/html_node/Bootstrappable-Builds.html), the [Guix full-source bootstrap (2023)](https://guix.gnu.org/en/blog/2023/the-full-source-bootstrap-building-from-source-all-the-way-down), [stage0/hex0](https://www.gnu.org/software/mes/manual/html_node/Stage0.html), and [LWN's overview](https://lwn.net/Articles/1088279/) show how to eliminate binary seeds.

Adoption: `hibuild bootstrap` models a documented verification ladder from a minimal trusted seed to the full toolchain built from source. Every rung is hashed and its provenance attested (§20.1); `boot-provenance` verifies the chain down to the seed, and `bootstrap-ladder` selects the shortest verified path. The Rust 2024 implementation remains canonical; self-hosting (`hiboot` / `hi1`) is intentionally excluded from scope.

### 24.3 Type-safe feature variability

Feature-oriented product lines need type checking across combinatorially many variants. [Type-safe feature-oriented product lines (FFJ)](https://arxiv.org/html/1001.3604v1), [Feature Featherweight Java](https://www.cs.cmu.edu/~ckaestne/pdf/GPCE08-FFJ.pdf), and [feature-oriented access control](http://www.cs.cmu.edu/~ckaestne/pdf/SCP_FOSD2010.pdf) give modular type systems that check all valid combinations without enumerating them.

Adoption: `feature<F>` conditions expressions and declarations on features; `effect config<C>` carries configuration constraints. `feature-typecheck` checks a feature-oriented module once under symbolic feature variables, `feature-variant-check` proves that the build's feature expression selects a valid variant, and `feature-specialize` emits only the selected code before optimization. This replaces preprocessor-style conditional compilation with a checked, algebraic configuration model — no textual `#ifdef` holes in proofs.

### 24.4 Compiler correctness for concurrent programs

[CompCertTSO (JACM 2013)](https://dl.acm.org/doi/10.1145/2487241.2487248), [certified separate compilation for concurrency (PLDI 2019)](https://dl.acm.org/doi/10.1145/3314221.3314595), [CompCertOC (PLDI 2025)](https://jhc.sjtu.edu.cn/~yutingwang/files/papers/pldi25.pdf), [verifying optimizations in the Promising Semantics](https://plax-lab.github.io/publications/promisingcomp/paper.pdf), [bridging language and hardware weak memory](https://plv.mpi-sws.org/imm/paper.pdf), and [RustMC stateless model checking (2026)](https://pure.royalholloway.ac.uk/ws/portalfiles/portal/71989788/rustmc_paper.pdf) address compilation in the presence of concurrency and weak memory.

Adoption: `concurrent-opt-verify` extends translation validation (§4.5) to our `atom<L>`/`parallel`/`structured` effects: each optimization must preserve behavior under the axiomatic memory model (§15.5), not just sequentially. `weak-mem-refine` proves that the compiler's reorderings are allowed by the declared memory model; `stateless-model-check` explores session/structured-concurrency interleavings in `hitest` with DPOR-style pruning. Together with totality and race-freedom by construction, this gives a compiler that cannot introduce a concurrency bug.

### 24.5 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `unikernel-lower` | `target unikernel` + drivers | Links app+OS into one sealed boot image |
| `sealed-world-verify` | closed-world call graph | Proves every effect/capability has a definition |
| `system-call-erase` | residual syscall stubs | Removes unreachable syscall paths |
| `image-emit` | linked image | Produces bootable image + manifest |
| `bootstrap-ladder` | seed + source rungs | Selects shortest verified bootstrap path |
| `boot-provenance` | build chain | Verifies provenance down to the seed |
| `feature-typecheck` | `feature<F>` modules | Symbolically typechecks all valid variants |
| `feature-variant-check` | build feature expression | Proves selected variant membership |
| `feature-specialize` | selected features | Removes inactive code before optimization |
| `concurrent-opt-verify` | concurrent effects + passes | Validates rewrites under weak memory |
| `weak-mem-refine` | reorderings + memory model | Proves allowed reorderings |
| `stateless-model-check` | interleavings | DPOR-pruned exploration in `hitest` |


## 25. Data-centric execution, verified dataflow, metamorphic testing, and sparse tensors

This pass covers the final data-movement and testing topics: processing-in-memory, incrementally verified dataflow, metamorphic compiler testing, and sparse tensor compilation.

### 25.1 Processing-in-memory and near-data computation

PIM research ([modern primer, arXiv 2012.03112](https://arxiv.org/abs/2012.03112), [broader primer PDF](https://people.inf.ethz.ch/omutlu/pub/ModernPrimerOnPIM_springer-emerging-computing-bookchapter21-extended.pdf), [SimplePIM, PACT 2023](https://www.computer.org/csdl/proceedings-article/pact/2023/425400a099/1TdF30V2rEA), [compiler-driven data-transfer reduction, DAC 2026](https://dl.acm.org/doi/10.1145/3770743.3804148), [DCC data-centric ML compilation, 2025](https://arxiv.org/html/2511.15503), [OptiPIM ILP optimization, ISCA 2025](https://dl.acm.org/doi/10.1145/3695053.3731041)) shows that moving computation to data is often cheaper than moving data to computation.

Adoption: `effect pim<Location>` marks computations that should execute at a memory-side unit; `DataMovement` and `PIMCompatibility` grades are inferred from access summaries. `pim-place` partitions the tensor/loop nest between host and PIM units, `pim-codegen` emits both sides with explicit transfer operations, and `pim-verify` proves that the split preserves semantics and that all transfers are accounted for in the grade. This extends the locality classes (§19.1) with a physically near-data backend. `hipim` explores placement alternatives.

### 25.2 Timely/differential dataflow with verified progress

[Timely dataflow/Naiad (CACM 2015)](https://cacm.acm.org/research/incremental-iterative-data-processing-with-timely-dataflow), [differential dataflow](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/01/differentialdataflow.pdf), [foundations of differential dataflow (FoSSaCS)](https://link.springer.com/chapter/10.1007/978-3-662-46678-0_5), [verified progress tracking (ITP 2021)](https://drops.dagstuhl.de/storage/00lipics/lipics-vol193-itp2021/LIPIcs.ITP.2021.10/LIPIcs.ITP.2021.10.pdf), and [Flo: semantic foundation for progressive streams (PACMPL 2025)](https://dl.acm.org/doi/10.1145/3704845) give a semantics for incremental, iterative streams.

Adoption: `effect dataflow<Timestamp>` carries logical timestamps and monotonicity facts. `progress-verify` proves that every emitted update advances timestamps and that loops terminate under the dataflow progress model; `incremental-grade` reports the work saved by reusing prior iterations (composing with Adapton, §15.3). Differential updates are linear capabilities, so no update is consumed twice. This makes HILANG's incremental and self-adjusting features available as a typed streaming abstraction.

### 25.3 Metamorphic testing for the compiler itself

Compiler testing surveys ([ACM CSUR 2020](https://dl.acm.org/doi/fullHtml/10.1145/3363562), [modern compiler fuzzing survey 2023](https://arxiv.org/html/2306.06884v3), [metamorphic testing survey](https://ieeexplore.ieee.org/document/7422146), [metamorphic relation automation](https://onlinelibrary.wiley.com/doi/full/10.1002/smr.2509), [property-based tools for metamorphic testing](https://arxiv.org/html/2211.12003v1)) address the oracle problem by checking relations between outputs.

Adoption: `hitest` gains a metamorphic mode: for each compiler pass and each transformation, agents declare metamorphic relations (e.g. `compile(f) ≡ compile(optimize1(f))`, renaming invariance, dead-code insertion invariance). `metamorphic-check` generates inputs from refinements/fuzz seeds, applies the relation, and verifies via the translation validator. Combined with cross-compiler/cross-optimization differential testing (§8.3), this catches optimizer bugs that a single golden output would miss.

### 25.4 Sparse tensor compilation

[TACO (PACMPL 2018)](https://dl.acm.org/doi/10.1145/3133901), [MLIR sparse support (TACO journal 2022)](https://dl.acm.org/doi/10.1145/3544559), the [MLIR `sparse_tensor` dialect](https://mlir.llvm.org/docs/Dialects/SparseTensorOps), [SparseTIR composable formats (2022)](https://arxiv.org/html/2207.04606v4), [format abstraction for sparse algebra](https://arxiv.org/html/1804.10112v2), and [Mosaic (PLDI 2023)](https://weiya711.github.io/publications/pldi2023.pdf) make sparsity a first-class compiler property.

Adoption: `SparseTensor<Index, Format, T>` extends `Array<Shape,T>` (§19.2) with a format/refinement pair. `sparse-format-check` verifies format invariants; `sparse-lower` reuses `POLY` and `tensor-lower` to emit format-specific iteration code; `sparse-composition` composes formats (SparseTIR-style) with proof that the composed layout preserves index semantics. Density and compression grades are reported in the manifest.

### 25.5 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `pim-place` | access summaries + PIM target | Partitions computation host/PIM with `DataMovement` grades |
| `pim-codegen` | placement plan | Emits both sides with explicit transfers |
| `pim-verify` | split program | Proves semantic preservation and transfer accounting |
| `progress-verify` | `dataflow<Timestamp>` | Proves timestamp progress and loop termination |
| `incremental-grade` | reuse facts | Computes saved work across iterations |
| `dataflow-linear-check` | differential updates | Proves each update consumed exactly once |
| `metamorphic-check` | relations + fuzz seeds | Generates and validates metamorphic test cases |
| `sparse-format-check` | `SparseTensor` format | Proves format invariants |
| `sparse-lower` | sparse ops + format | Emits format-specific iteration code |
| `sparse-composition` | composed formats | Proves composed layout preserves index semantics |
| `density-grade` | sparsity refinements | Computes/ reports density and compression grades |
| `transfer-budget-check` | transfer grades | Rejects plans exceeding declared data-movement budget |

On HILANG these passes read typed specifications, not strings: a program declares a constant `std::pim` `PimProgram` (`perform offload(p)`), a `std::dataflow` `Dataflow` (`perform run(d)`), or constant `std::sparse` matrices (parameterless total functions of type `SparseTensor Coord fmt Int`). `pim-place` partitions kernels between host and memory exactly by data movement, `pim-codegen` (`--emit pim`) writes both sides with explicit transfers, `pim-verify` replays the split against the original by version tracking, and `transfer-budget-check` rejects a split over its budget. `progress-verify` proves pointstamp progress (every cycle passes a feedback edge that advances time), `dataflow-linear-check` that each differential update is consumed once, and `incremental-grade` reports the work saved across iterations. `sparse-format-check` proves the format invariants (no duplicate or negative coordinates), `sparse-composition` and `density-grade` report on the constant matrices, `metamorphic-check` runs each `@[metamorphic(…)]` relation through the CORE evaluator, and `sparse-lower` compiles matrix operations of a `Csr` tensor to compressed-row loops over a `CsrMatrix` built once where the tensor is bound.


## 26. Tiered memory, safety-critical qualification, and trustworthy optimized debugging

This pass addresses three remaining production concerns: compiler-directed placement across CXL memory tiers, tool qualification for safety-critical use, and debug information that stays correct under aggressive optimization.

### 26.1 CXL and compiler-directed memory tiering

CXL tiering research — [TPP (ASPLOS 2023)](https://dl.acm.org/doi/10.1145/3582016.3582063), [NeoMem hardware/software co-design](https://arxiv.org/html/2403.18702v2), [HybridTier (ASPLOS 2025)](https://dl.acm.org/doi/10.1145/3676642.3736119), [S-Tiering with CHMU (IEEE TC 2026)](https://www.computer.org/csdl/journal/tc/2026/04/11363382/2dB06YGgHKg), [tiered memory beyond hotness (OSDI 2025)](https://www.usenix.org/system/files/osdi25-liu.pdf), and [Memstrata virtualization (OSDI 2024)](https://www.usenix.org/system/files/osdi24-zhong-yuhong.pdf) — shows that hardware-managed hotness alone is insufficient; semantics-aware placement wins.

Adoption: `effect tier<MemoryTier>` annotates allocations/regions with a declared tier (DRAM, CXL, NVM via `pmem`). `tier-place` uses access-summary refinements and `Locality` grades (§19.1) to choose placement; `tier-migrate` inserts migration points with proven safety (linear tokens are suspended/moved, never duplicated); `tier-grade` computes `TierLatency` and `MigrationCost` bounds. Unlike OS-only hotness heuristics, the compiler knows *which* accesses are semantically hot from the refinements. Placement decisions are hashed into the manifest, so a tier change is auditable.

### 26.2 Safety-critical tool qualification

Software tool qualification ([systematic literature review, JSERD 2025](https://journals-sol.sbc.org.br/index.php/jserd/article/view/6011), [DO-330 considerations](https://ldra.com/do-330/), [ISO 26262 tool qualification](https://automotivespin.isti.cnr.it/wp-content/uploads/2021/09/automotivespin.isti.cnr.it-7-17w-bagnara.pdf), [test tool qualification](https://ldra.com/wp-content/uploads/ldra/Test-tool-qualification-for-functional-safety-White-Paper-v2.0.pdf), [CompCert qualification for avionics (ERTS 2026)](https://www.isit.fr/documents/2113/erts2026-absint_paper_35.pdf), [Arm safety tools](https://developer.arm.com/community/arm-community-blogs/b/automotive-blog/posts/safety-development-with-arm-tools)) requires evidence that a tool cannot introduce or fail to detect errors.

Adoption: a `cert` mode produces a qualification bundle: `tool-error-analysis` classifies tool impact and error-detection confidence; `validation-suite-gen` generates the validation programs from specs and metamorphic relations (§25.3); `qualification-evidence` packages compiler version hashes, validation results, known-anomaly list, and independence arguments; `cert-check` verifies the bundle before release. Because our compiler is proof-carrying and translation-validated, much of the "compiler correctness" evidence already exists (§4.5, §16.2) — qualification packages it in the form standards expect. `hicert` explores qualification obligations.

### 26.3 Trustworthy debug information for optimized binaries

Optimized binaries routinely lose or corrupt debug info ([debug information validation, PLDI 2020](https://faculty.cc.gatech.edu/~qzhang414/papers/pldi20_yuanbo1.pdf), [Who's Debugging the Debuggers?, ASPLOS 2021](https://arxiv.org/html/2011.13994v2), [debugging debug info with dynamic call trees, PACMPL 2026](https://dl.acm.org/doi/10.1145/3798213), [optimized debug info metrics, CGO 2026](https://www.computer.org/csdl/proceedings-article/cgo/2026/11395216/2elc1fMhTKE), [symbolic debugging thesis, 2025](https://iris.uniroma1.it/bitstream/11573/1759839/1/Tesi_dottorato_Assaiante.pdf)). Our DAP work (§6.5) must not be built on a broken source map.

Adoption: debug metadata is part of the translation-validation chain: `debug-refine` maps source spans, proof/ghost variables, and linear-token lifetimes through every pass; `debug-verify` checks that every optimized value still has a valid source location or an explicit "optimized away" certificate; `ghost-state-emit` exposes erased proofs and grades to DAP without affecting runtime; `optimized-debug-check` runs dynamic call-tree tests from `hitest` to validate the DWARF empirically. A binary can be fully optimized *and* honestly debuggable.

### 26.4 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `tier-place` | region summaries + target tiers | Chooses DRAM/CXL/NVM placement with grades |
| `tier-migrate` | placement plan + linear tokens | Inserts safe migration points |
| `tier-grade` | access summaries | Computes `TierLatency`/`MigrationCost` bounds |
| `tool-error-analysis` | compiler architecture | Classifies tool impact and error-detection confidence |
| `validation-suite-gen` | specs + metamorphic relations | Generates qualification validation programs |
| `qualification-evidence` | validation results + hashes | Packages DO-330/ISO-26262-style evidence |
| `cert-check` | qualification bundle | Verifies bundle before release |
| `debug-refine` | source spans + IR | Carries debug mapping through all passes |
| `debug-verify` | optimized binary + mapping | Validates source locations / optimized-away certificates |
| `ghost-state-emit` | proofs + grades | Emits ghost variables for DAP |
| `optimized-debug-check` | DWARF + dynamic traces | Empirically validates debug info quality |
| `tier-budget-check` | tier grades | Rejects placements exceeding latency/migration budgets |

On HILANG these passes read the operations of std's `Tier`, `Qual` and `Debug` effects (`std::debuginfo` declares `Debug` and its `SourceLoc` values) as typed traces: `tier-place`, `tier-migrate` and `tier-grade` place objects across the declared tiers per phase, insert migrations at phases where nothing is borrowed, and grade latency and migration cost, which `tier-budget-check` holds to the declared budget; `tool-error-analysis` classifies components by ISO 26262-8 tool impact and detection, `validation-suite-gen` (`--emit validation-suite`) generates metamorphic validation programs run against a reference evaluator, `qualification-evidence` (`--emit qualification`) hash-chains the evidence and `cert-check` verifies the chain; `debug-refine` carries source locations through the recorded optimization steps, `debug-verify` checks the final line table and optimized-away certificates, `ghost-state-emit` (`--emit dap-ghosts`) writes ghost variables for DAP, and `optimized-debug-check` measures stepping quality.


## 27. Agent-oriented programming and typed LLM interaction

The language is authored by AI agents; this pass makes the agent's own domain first-class: BDI-style mental states and typed, constrained language-model interaction.

### 27.1 BDI and agent-oriented programming

BDI agent architectures ([IJCAI 2020 survey](https://ijcai.org/proceedings/2020/684), [review of agent-based programming for MAS](https://www.mdpi.com/2073-431X/10/2/16), [agent programming in the cognitive era](https://link.springer.com/article/10.1007/s10458-020-09453-y), [Jason/AgentSpeak](https://jason-lang.github.io/), [overview of BDI languages](http://lia.deis.unibo.it/books/woa2005/papers/2.pdf), [20 years of AOP](https://intimate-computing.net/my-papers/2012/riemsdijk12aop.pdf)) model agents as beliefs, desires, and intentions with plan libraries reacting to events.

Adoption: `effect agent<Goal>` introduces typed mental state. A `belief` is a linear/refined fact base; a `desire` is a temporal goal (`tla<Spec>` / `temporal<LTL>`, §21.2/§19.3); an `intention` is a currently committed plan with a `FailureBudget`. `bdi-plan-check` proves a selected plan's preconditions from beliefs and that it advances the goal under the temporal spec; `belief-consistency` uses the SMT context to reject contradictory beliefs; `goal-refinement-check` proves that subgoals refine the parent goal. Agent-to-agent communication uses sessions (§17.2), so no message is orphaned. Assurance shields (§19.6) constrain plan selection: an agent cannot choose a plan whose effects violate a declared safety property.

### 27.2 Typed LLM interaction and constrained decoding

Language-model programming research — [LMQL (language reference)](https://lmql.ai/docs/latest/language/reference.html), [constraints](https://lmql.ai/docs/latest/language/constraints.html), [LMQL project](https://github.com/eth-sri/lmql), ["Prompting Is Programming" (PACMPL 2023)](https://dl.acm.org/doi/10.1145/3591300), [JSONSchemaBench (2025)](https://arxiv.org/abs/2501.10868), [SGLang structured execution (NeurIPS 2024)](https://proceedings.neurips.cc//paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf), [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs), and [constrained-decoding cost (ICML 2026)](https://proceedings.mlr.press/v306/reddy26a.html) — shows that structured output must be specified, efficient, and validated.

Adoption: `effect llm<Schema>` is a declared effect whose operations are `generate`, `constrain`, and `complete`. The `Schema` is a HILANG refinement/format (reusing `parse<Format>`, §22.2) that drives constrained decoding; `llm-schema-check` detects over- and under-constrained schemas (the JSONSchemaBench failure modes) using SMT reachability; `constrained-decode-lower` emits token-level allow-masks for the target runtime; `token-grade` and `Cost` bound prompt/completion tokens; `kv-cache-plan` reuses prefixes in the SGLang spirit. Crucially, `output-verify` re-parses the generated text with the verified parser and proves the postcondition before the value enters typed code — an LLM output is never trusted merely because a decoder constrained it. `llm-shield-check` additionally applies the runtime assurance shield (§19.6) to model actions.

### 27.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `bdi-plan-check` | beliefs + goal + plan | Proves plan applicability and goal progress |
| `belief-consistency` | belief refinements | SMT-checks consistency of the belief base |
| `goal-refinement-check` | subgoals/parent goal | Proves temporal refinement |
| `plan-selection-verify` | plan library + shield | Proves selected plans satisfy safety specs |
| `agent-session-check` | agent messages | Verifies sessions are well-branched and complete |
| `llm-schema-check` | `llm<Schema>` | Detects over/under-constrained schemas by SMT |
| `constrained-decode-lower` | schema + target runtime | Emits token allow-masks / grammar constraints |
| `token-grade` | prompt/completion | Computes token-count and cost grades |
| `kv-cache-plan` | prompt prefixes | Plans prefix reuse with correctness proofs |
| `output-verify` | generated text + format | Re-parses and proves output refinement |
| `llm-shield-check` | model output + shield | Enforces runtime assurance on actions |
| `prompt-template-typecheck` | staged prompt templates | Types/escapes templates like code |

On HILANG the agent is `std::bdi` data under the effect `BDI` (literals `Is p`/`IsNot p`, `AllOf`/`AnyOf` refinements, `Plan`, `Shield`, `Dialog`, `Message`) and the model interaction `std::llm` data under `LLM` (`Schema` with `Bounded`, `Choice`, `Text n`, `AnyText` fields and `Below`/`AtMost`/`Equal` constraints; `Template` with `Say`, `TextHole`, `IntHole` parts filled by `TextArg`/`IntArg`; `Guard` and `Proposal`). The checks reject at the clause, plan, message, schema or fill. `constrained-decode-lower` writes the schemas' GBNF grammars (`--emit llm-grammar`, text as printable ASCII, one byte per character, so `Text n` bounds bytes), validated against the decoding mask and each schema's witness; `output-verify` adds a validator `S_valid` per schema (kernel re-admitted) and requires it to accept every recorded output; `llm-shield-check` adds `d_shield (verb : String) (amount : Int) : Bool` and checks it decides every proposal as the guards do.



## 28. Verified in-network computation, certified mechanisms, and proof-aware repositories

This pass adds three final domains: formally verified data-plane programs, machine-checked economic mechanisms, and repository-scale proof-aware tooling for the agents that write HILANG.

### 28.1 Verified P4-style in-network pipelines

P4 research provides a strong formal foundation: [Petr4 (PACMPL 2021)](https://dl.acm.org/doi/10.1145/3434322), [HOL4P4 small-step semantics (TOPLAS 2024)](https://doi.org/10.1145/3649819), [K/P4K semantics](https://arxiv.org/abs/1804.01468), [Nano P4 in Isabelle/HOL](https://matryoshka-project.github.io/pubs/blaser_msc_thesis.pdf), [foundational verification of stateful P4](https://www.cs.princeton.edu/~appel/papers/FoundationalVerificationP4.pdf), [comprehensive whole-switch packet verification (2024)](https://arxiv.org/html/2412.19908), [proof-producing symbolic execution](https://www.soundandcomplete.org/vstte2024/vstte2024-paper5-pre_conference_version.pdf), [parser equivalence checking (Leapfrog)](https://p4.org/automatically-checking-p4-parser-equivalence-with-leapfrog/), [Gauntlet compiler testing](https://github.com/nyu-systems/gauntlet), and [HOL4P4.EXE verified software switch (VSTTE 2025)](https://systemf.epfl.ch/etc/vstte2025/preprints/HOL4P4.EXE:%20A%20Formally%20Verified%20P4%20Software%20Switch.pdf). The key lesson: control-block correctness is insufficient — parsers, deparsers, recirculation, stateful objects, and target externs must be verified together.

Adoption: `effect net<Pipeline>` describes a packet-processing pipeline with typed parser/deparser, match-action tables, stateful objects, and extern contracts. `p4-parse-verify` proves parser termination and equivalence; `match-action-verify` proves each table action preserves policy invariants; `stateful-packet-verify` proves multi-packet properties over stateful objects; `whole-switch-verify` composes these with fixed-function and recirculation contracts into an end-to-end switch theorem. Compilation to SmartNIC/eBPF targets (§17, §20.2) reuses the same proof, and `gauntlet`-style differential testing checks the generated pipeline against the reference semantics.

### 28.2 Certified mechanism design

Economic mechanisms can be machine-checked: [mech.v framework in Coq/MathComp](https://hal.science/hal-03666871v1), [typed language for truthful one-dimensional mechanism design](http://citeseerx.ist.psu.edu/viewdoc/summary?doi=10.1.1.300.803), [computer-aided verification of DSIC/BIC](https://arxiv.org/abs/1502.04052), [VCG truthfulness for sponsored search](https://www.cri.minesparis.psl.eu/classement/doc/A-750.pdf), [HOARe2 relational refinement types for mechanism design and privacy](https://doi.org/10.1145/2676726.2677000), [Hoare logic for subgame-perfect mechanisms](https://arxiv.org/abs/cs/0211002), and [RocqPL 2026 tie-breaking proofs](https://popl26.sigplan.org/details/rocqpl-2026-papers/4/Abstract-VCG-Tie-breaking-rules-in-VCG-mechanism-design).

Adoption: `effect market<Mechanism>` carries economic properties as refinement types: `DSIC`, `BIC`, `Efficient`, `BudgetBalanced`, and `IndividuallyRational`. `ic-refinement-check` proves incentive compatibility as a relational refinement property (for every type/misreport, truthful reporting maximizes utility), reusing HOARe2-style relational reasoning; `monotonicity-infer` automatically proves monotonicity of single-parameter allocation rules; `payment-synth` derives critical-value payments from a proved monotone allocation; `tie-break-verify` proves tie-breaking rules preserve IC. Agents writing auction or market code get economic guarantees at the same level as memory safety.

### 28.3 Proof-aware repository graphs for agents

Repository-scale verified generation is an active 2026 frontier: [Vero benchmark (agents build formally verified repositories)](https://arxiv.org/abs/2608.13522), [RagVerus (retrieval-augmented proof synthesis)](https://arxiv.org/html/2502.05344), [repository-level verification with LLMs](https://arxiv.org/html/2509.25197), [RANGER repository knowledge graph](https://arxiv.org/html/2509.25257), [CodexGraph](https://aclanthology.org/2025.naacl-long.7.pdf), [GraphCodeAgent](https://arxiv.org/abs/2504.10046), [SemanticForge with SMT constraints](https://www.inno-press.com/index.php/JAAI/article/view/65), [QLCODER (LSP + CodeQL execution feedback)](https://proceedings.iclr.cc/paper_files/paper/2026/file/2adf01ab15adde8820622f7f24bd516b-Paper-Conference.pdf), and [SEEK secure code generation](https://arxiv.org/abs/2610.14968).

Adoption: `hils` maintains a **proof-aware repository graph** whose nodes are modules, declarations, specs, proof states, diagnostics, lemmas, tests, and security queries, with edges for dependency, refinement, and blame. `repo-graph-build` derives it incrementally from the query engine (§4.1); `spec-index` indexes by formal obligation rather than natural-language similarity; `proof-state-retrieve` returns relevant lemmas/invariants for the current goal; `lsp-verify-loop` closes the loop: agent edit → query recheck → structured proof diagnostic → retrieved lemma → repair. This is the toolchain-level realization of the agent-first axiom (A1).

### 28.4 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `p4-parse-verify` | pipeline parser | Proves termination and parser equivalence |
| `match-action-verify` | tables + policy | Proves actions preserve policy invariants |
| `stateful-packet-verify` | stateful objects | Proves multi-packet invariants |
| `whole-switch-verify` | pipeline + externs + recirculation | Composes end-to-end switch theorem |
| `ic-refinement-check` | `market<Mechanism>` | Proves DSIC/BIC as relational refinement |
| `monotonicity-infer` | allocation rule | Proves/produces monotonicity witness |
| `payment-synth` | monotone allocation | Derives critical-value payments |
| `tie-break-verify` | tie-breaking rule | Proves IC preservation |
| `repo-graph-build` | module + kernel | Builds the declaration and module graph with a content address per declaration and what an edit of each makes the kernel recheck |
| `spec-index` | theorems | Indexes the module's lemmas by the symbols of their statements |
| `proof-state-retrieve` | goals + index | Ranks the lemmas for each goal by TF-IDF similarity of their statements |
| `lsp-verify-loop` | goals + kernel | Drives an edit–check–repair session on every goal with the kernel's prover and reports its rounds, diagnostics and script |

On HILANG a pipeline is a `std::p4` `Pipeline` value (`perform install(p)`): parsers of states extracting one integer field and selecting the next state, exact-match tables of actions built from `SetField`, `Forward`, `Drop`, `Count`, `Recirculate`, registers, policies and a recirculation bound. The four checks explore the packet space the constants induce (every register state reachable for `stateful-packet-verify` and `whole-switch-verify`) and reject at the parser or the violated policy. `hic --emit p4` compiles a pipeline whose whole-switch theorem holds to P4₁₆ for v1model, validated by `p4test` when installed and otherwise structurally (balanced blocks, transitions to declared states, declared actions and tables, one main). A mechanism is a `std::mech` `Mechanism` whose `allocate : List Int -> List Bool` and `PayBy` payment are HILANG functions the passes evaluate on every bid profile of the grid: `ic-refinement-check` proves truthfulness and individual rationality, `monotonicity-infer` monotonicity, `tie-break-verify` the declared `TieBreak`, and `payment-synth` adds `d_payment` (`std::mech.criticalPayment` on the grid), checked against the critical values on every profile.


## 29. Normative institutions and QoS-aware edge placement

This pass extends the agent stack with institutional norms (roles, obligations, permissions, sanctions) and gives the distributed stack a typed QoS placement model for cloud–fog–device hierarchies.

### 29.1 Normative multi-agent institutions

MOISE+ ([structural/functional/deontic model](https://moise.sourceforge.net/doc/publications/Hubner-sbia2002.pdf), [development issues](https://jomifred.github.io/pubs/2007/Hubner-ijaose-2007.pdf)) defines roles, missions, and deontic relations; NPL/NOPL ([normative programming](https://ceur-ws.org/Vol-494/coinpaper1.pdf), [implementation](https://github.com/moise-lang/npl)) give an executable normative language; [computational models survey](https://drops.dagstuhl.de/storage/02dagstuhl-follow-ups/dfu-vol004/DFU.Vol4.12111.71/DFU.Vol4.12111.71.pdf), [LTL formalization of organizational constraints](https://www.ifaamas.org/Proceedings/aamas2010/pdf/01%20Full%20Papers/17_03_FP_0597.pdf), [normative multi-agent programs and logics](https://drops.dagstuhl.de/storage/16dagstuhl-seminar-proceedings/dsp-vol09121/DagSemProc.09121.23/DagSemProc.09121.23.pdf), [rule-based norms for electronic institutions](https://doi.org/10.1007/s10458-008-9059-4), and [deontic logic programming](https://www.ifaamas.org/Proceedings/aamas2012/papers/Z7_11.pdf) supply the semantics.

Adoption: `effect norm<Institution>` declares a three-part institution: structural roles, functional missions, and deontic relations `per(role, mission, tc)` / `obl(role, mission, tc)` with the theorem `obl ⇒ per` and role inheritance. Obligations have typed lifecycle states (active, fulfilled, unfulfilled, inactive) with temporal deadlines expressed in `temporal<LTL>` (§19.3). `deontic-consistency` and `norm-conflict-check` prove no contradictory obligations arise from overlapping roles; `role-mission-check` proves mission assignment; `obligation-liveness` proves every obligation reaches fulfilled or explicitly sanctioned state; `sanction-lower` compiles sanctions into effect handlers, so violation has defined behavior, not ambient failure. This composes with `agent<Goal>` (§27.1) and `shield<Spec>` (§19.6): norms constrain which plans an agent may select.

### 29.2 QoS-aware edge/fog placement

Edge/fog languages and placement research — [a language for programming edge clouds (arXiv 1906.09962)](https://arxiv.org/abs/1906.09962), [survey of fog programming](https://dl.acm.org/doi/10.1145/3366613.3368120), [feature-based fog modeling language survey](https://doi.org/10.1016/j.future.2022.08.010), [resource allocation survey (ACM CSUR 2023)](https://dl.acm.org/doi/full/10.1145/3586181), [QoS scheduling taxonomy](https://dl.acm.org/doi/10.1145/3513002), [Green application placement with latency/bandwidth constraints](https://ar5iv.labs.arxiv.org/html/2110.13039), [how to place your apps in the fog](https://arxiv.org/pdf/1901.05717), [Foggy's bandwidth/latency/jitter model](https://ar5iv.labs.arxiv.org/html/1810.00179), [FogBrain eligible placements](https://pages.di.unipi.it/forti/fogbrain/quickstart.html), and [CRAFT latency/cost placement](https://arxiv.org/abs/2507.12445) — treat placement as a constrained optimization problem with explicit QoS declarations.

Adoption: `effect edge<Topology>` declares device/fog/cloud nodes, links with `Latency`, `Bandwidth`, `Jitter`, and capacity grades. `topology-typecheck` validates the declarations; `qos-solve` uses SMT/ILP to choose a placement satisfying declared end-to-end latency/bandwidth constraints; `edge-place` partitions tasks across nodes using session endpoints for communication (§17.2); `failover-plan` and `shadow-replica-check` place and verify shadow replicas in the primary-fog style; `energy-place` optimizes energy as a grade. `placement-verify` proves the placed program's grades satisfy the declared QoS contract. This composes with `locality` (§19.1), `pim` (§25.1), and `tier` (§26.1) into one placement stack. `hideploy` explores placements interactively.

### 29.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `deontic-consistency` | institution spec | Proves permissions/obligations consistent |
| `role-mission-check` | roles + missions | Verifies role-based mission assignment |
| `obligation-liveness` | obligation lifecycle | Proves fulfilled/sanctioned for every obligation |
| `norm-conflict-check` | overlapping roles/norms | Detects and proves away conflicts |
| `sanction-lower` | sanction declarations | Compiles sanctions to effect handlers |
| `topology-typecheck` | `edge<Topology>` | Validates node/link declarations |
| `qos-solve` | QoS constraints + topology | Solves latency/bandwidth/capacity placement |
| `edge-place` | task graph + solution | Partitions tasks across device/fog/cloud |
| `failover-plan` | primary/shadow nodes | Plans failover with proved bounds |
| `shadow-replica-check` | replicas + sessions | Verifies replica consistency |
| `energy-place` | energy grades | Optimizes placement for energy |
| `placement-verify` | placed program + QoS spec | Proves declared QoS satisfied |

On HILANG an institution is a `std::norms` `Institution` (roles, `Assignment`s, `Mission`s, `Norm`s with `May`, `MustNot`, `Must deadline`, `Precedence`, `Sanction`s) established with `perform establish(i)` and the agents' acts with `perform does(a)`; the checks reject at the offending norm, mission or assignment, and `sanction-lower` adds `d_penalty` and `d_onTime` (kernel re-admitted). A placement program is a `std::edge` `Topology` (`perform deploy(t)`), `Service`s with optional pin and deadline, and a `Replication` history; `edge-place`, `energy-place` and `failover-plan` are written by `--emit edge-placement`, `energy-placement` and `failover-plan`, each re-checked for feasibility before it is written.



## 30. Bitememporal data, energy-aware scheduling, and verified deterministic reclamation

This pass addresses resource-aware scheduling, temporal data semantics, and the correctness of the runtime itself.

### 30.1 Energy- and phase-aware scheduling

Program phases and heterogeneous cores are a performance concern: [compiler-assisted big.LITTLE scheduling](https://arxiv.org/abs/1903.07038) shows that compilers can expose program phases to the scheduler for latency/energy tradeoffs. HILANG treats these as declared performance grades, not as environmental claims.

Adoption: `energy-grade` is emitted from measured/derived `Energy` grades. `phase-extract` attaches compiler-known program phases to the schedule; `phase-schedule` solves a constrained optimization over spatial placement (§29.2) and core selection subject to declared `Time`/`SLO` grades; `slo-budget` rejects schedules that violate latency SLOs. The manifest records `Energy` and the schedule hash.

### 30.2 Bitemporal data types and typed temporal queries

Temporal databases distinguish valid time (truth in the world), transaction time (belief recorded by the DB), and bitemporal time ([semantic foundations](https://cs.arizona.edu/sites/default/files/TR96-02.pdf), [transaction/valid/reference time](https://archive.nyu.edu/jspui/handle/2451/14356), [TSQL2 spec](https://www2.cs.arizona.edu/~rts/initiatives/tsql2/finalspec.pdf), [XTDB bitemporality](https://v1-docs.xtdb.com/concepts/bitemporality/), [2026 systematic review](https://link.springer.com/article/10.1007/s42488-026-00162-x)); language-integrated temporal query ([λTLINQ/λVLINQ, arXiv 2210.12077](https://arxiv.org/abs/2210.12077)) and temporal refinement types ([temporal refinements for guarded recursive types](https://pmc.ncbi.nlm.nih.gov/articles/PMC7984570/), [local temporal reasoning](https://terauchi.w.waseda.jp/papers/csllics14-ltr.pdf), [synchronous refinement types](https://dl.acm.org/doi/full/10.1145/3674657)) give the PL foundation.

Adoption: `Bitemporal<T, ValidTime, TxTime>` is a refined datatype with invariants: no overlapping valid-time intervals for a key, transaction time never in the future, and append-only recorded history. Typed query operations `asOf tx`, `validAt vt`, `bitemporalAt vt tx` return `Valid<T>`, `Tx<T>`, or `T` respectively, preventing accidental mixing of truth and belief. `temporal-key-check` and `bitemporal-nonoverlap` prove temporal integrity constraints; `temporal-query-type` checks operations; `snapshot-equiv` proves semantics-preserving erasure to ordinary relational algebra (the λLINQ strategy). Coinductive temporal refinements (§18.5) handle infinite histories.

### 30.3 Verified deterministic reclamation

There is no collector to verify: axiom A13 removes GC, RC, finalizers, write barriers, and safepoints from emitted programs. What must be verified is the deterministic discipline itself. The RustBelt-style ownership model (§16.1) and region proofs (§13.2) establish that every allocation has exactly one deallocation point.

`linear-drop-verify` proves that each `1` token reaches exactly one last use and that its drop dominates no live alias. `region-reset-verify` proves that a region reset occurs only when no live reference into that region remains and that all allocations in the region are covered by exactly one reset. `ownership-alignment-check` proves that stack slots, region reserves, and register lifetimes agree so no value is reclaimed twice. `no-implicit-reclaim-check` scans the final IR and manifest to certify the absence of refcount fields, root maps, write barriers, finalizers, and collector entry points — a release-blocking check.

### 30.4 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `energy-grade` | energy measurements | Computes auditable `Energy` grade |
| `phase-extract` | compiler IR | Exposes program phases for scheduling |
| `phase-schedule` | phases + placement + SLOs | Solves spatial/core schedule |
| `slo-budget` | schedule + SLO grades | Rejects schedules violating latency bounds |
| `temporal-key-check` | bitemporal schema | Verifies temporal key/lifespan constraints |
| `bitemporal-nonoverlap` | valid intervals | Proves no overlapping valid-time facts |
| `temporal-query-type` | query ops | asOf/validAt/bitemporalAt return `Valid T`, `Tx T`, `Option T`; a `ValidHistory`/`TxHistory` the program builds itself is rejected |
| `snapshot-equiv` | temporal query | Proves semantics-preserving erasure to relational algebra |
| `linear-drop-verify` | linear last-use facts | Proves one drop per owned value, no live alias at drop |
| `region-reset-verify` | region lifetimes | Proves safe single reset and full coverage of region allocations |
| `ownership-alignment-check` | stack/region/register lifetimes | Proves no double reclamation and no dangling references |
| `no-implicit-reclaim-check` | final IR + manifest | Certifies absence of GC/RC/barriers/finalizers/safepoints |

On HILANG `phase-extract`, `phase-schedule`, `slo-budget` and `energy-grade` read a pipeline function marked `@[slo(µs)]`: its phases are the calls of `@[phase(kilocycles)]` functions in its body, ordered by the data flow through its let bindings, scheduled on the cores of the program's `std::energy` `Platform`; `slo-budget` rejects the pipeline when no assignment meets the SLO.


## 31. Verifier-grounded neural proof search and content-addressed formal artifacts

This pass brings in the 2025–2026 convergence of LLMs and proof assistants: the neural model proposes, the kernel decides. It also adds the formal-library infrastructure needed to make proof artifacts content-addressed, independently checkable, and provenance-safe.

### 31.1 Verifier-grounded neural proof search

Formal proof search has shifted from "LLM writes plausible proofs" to **verifier-grounded search**: [Nature Computational Science on reliable AI-driven mathematical discovery](https://www.nature.com/articles/s43588-026-01103-9), [AlphaProof/IMO-level RL](https://pmc.ncbi.nlm.nih.gov/articles/PMC12999475/), [formal proof search for research mathematics](https://arxiv.org/abs/2605.22763v2), [h1: simple Lean-4 loop with verifier feedback](https://arxiv.org/abs/2610.35962), [Reap: policy–value MCTS in Lean](https://arxiv.org/html/2611.02678), [NanoProof: open reproducible prover](https://arxiv.org/abs/2610.11605), [process-level RL with tactic supervision](https://arxiv.org/html/2606.20068), [compiler-guided adaptive search on real projects](https://arxiv.org/html/2608.18084), [FormalProofBench](https://arxiv.org/html/2603.26996), [FormalRewardBench](https://arxiv.org/abs/2605.10141), and the [CACM overview](https://dl.acm.org/doi/full/10.1145/3750038).

Adoption: `hirepl`/`hirepair` gain a proof-search mode. `proof-state-serialize` exports the current obligation exactly as the LSP sees it (§6.5); `mcts-proof-search` runs policy–value guided AND–OR search over proof states with replay verification; `tactic-policy-verify` re-checks every proposed tactic in the kernel before acceptance; `proof-replay-verify` ensures replayed states are reproducible under the same environment hash; `failed-attempt-reuse` stores failed attempts with their diagnostics and reuses them as compiler-guided context (the real-project setting). The neural model is never trusted: it only proposes terms/tactics; only the small kernel (F19) admits them. Process-level rewards are derived from kernel feedback (solved subgoals, reduced obligations), and cost budgets (§3.4 `proof_budget`) bound search. `hiproof` is the proof-search exploration tool.

### 31.2 Content-addressed formal declaration artifacts

Mathlib-scale formal infrastructure is becoming artifact-oriented: [Axle declaration/proof-state extraction](https://arxiv.org/html/2606.26442), [Lean4Lean: external checker in Lean](https://arxiv.org/html/2403.14064v2), [Ix zk certificates with explicit trust caveats](https://reservoir.lean-lang.org/@argumentcomputer/ix), [network analysis of Mathlib](https://arxiv.org/html/2604.24797v2), [probe-lean atomization with axiom/`sorry` taint](https://github.com/Beneficial-AI-Foundation/probe-lean/blob/main/README.md), [provenance-safe reuse: proved vs assumed](https://theoremforces.org/docs/reproducible-environments), [Lean processing pipeline/content-addressing work](http://cambium.inria.fr/seminaires/transparents/20260424.Sebastian.Ullrich.pdf), [LEAN-GitHub extraction at scale](https://arxiv.org/html/2407.17227), [Lean Pool proof compression](https://arxiv.org/html/2609.25199), [compiled-packet trust warning](https://moiseevigor.github.io/research/proof-atlas/compiled-replay/), and [CompCert4Lean agentic port](https://arxiv.org/abs/2611.21084).

Adoption: a HILANG declaration artifact is a content-addressed atom containing source, elaborated type/term, transitive dependencies (type deps separated from proof deps), aux-constant folding, axiom/trusted-constant list, `sorry`/unverified status, proof-state trace, minimal import set, toolchain/elaborator hash, and environment digest. `declaration-artifact-export` emits it; `proof-atom-index` indexes it; `axiom-taint-track` propagates trusted-constant and `sorry` taint so no assumed interface is mistaken for a proved fact; `external-kernel-check` re-checks with the independent Rust kernel (`crates/hi-kernel`) and, where configured, an independent checker in the spirit of Lean4Lean; `zk-cert-check` optionally verifies a succinct certificate **with the explicit caveat that it certifies checking, not the compiler** (the Ix warning); `proof-compress-verify` accepts compressed proofs only after recheck; `provenance-safe-reuse` distinguishes exact source-backed imports from copied snippets and assumptions. `himath` explores formal-library reuse and compression.

### 31.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `proof-state-serialize` | theorems + obligations | Serializes every proof state (hypotheses, goal, discharging certificate) and re-verifies the certificates on the serialized goals (`--emit proof-state`) |
| `mcts-proof-search` | proof states | UCT search over the kernel's own tactics; the kernel checks every candidate script, and the found and recorded proof sizes are reported |
| `tactic-policy-verify` | `@[propose(script)]` | Kernel-checks every proposed tactic script; a script the kernel does not admit is rejected |
| `proof-replay-verify` | module bytes | Re-encodes the module and replays every theorem twice from the bytes; any difference is rejected |
| `failed-attempt-reuse` | `@[failed(script)]` | Re-runs each recorded failed attempt and reports the kernel's diagnostic as context |
| `declaration-artifact-export` | declarations | Emits content-addressed declaration atoms with their type and proof dependencies, each re-verified (`--emit proof-atoms`) |
| `proof-atom-index` | proof atoms | Indexes the atoms by statement and by dependency |
| `axiom-taint-track` | theorems | Rejects a theorem that holds only vacuously: its hypotheses contradict each other, or it cites one whose hypotheses do |
| `external-kernel-check` | module bytes | Runs the full kernel check from the module's bytes alone |
| `zk-cert-check` | certificates | Binds every certificate to its own obligation's goal digest and reports the trust boundary of its checker |
| `proof-compress-verify` | found proofs | Accepts a smaller proof only after the kernel re-checks it |
| `provenance-safe-reuse` | proof dependencies | Classifies what each proof reuses: proved here, imported, a definition, or assumed |


## 32. Typed federated learning and fault-tolerant quantum compilation

This pass adds two advanced domains that compose many existing effects: privacy-preserving federated protocols and error-corrected quantum computation with proof-carrying compilation.

### 32.1 Typed federated learning protocols

Federated learning research now has both typed languages and verified protocol theory: [A Typed Tensor Language for Federated Learning](https://arxiv.org/html/2605.21103v1) (client-local tensor computation, mergeable aggregation, shared-only post-processing, shared-state factorization theorem, differentiable fragment), [asynchronous multiparty session types for FL](https://arxiv.org/abs/2504.21108) (safety, deadlock-freedom, liveness, session fidelity), [CSP orchestration verification](https://arxiv.org/abs/2306.14529), [TensorFlow Federated](https://github.com/google-parfait/tensorflow-federated/) with strongly typed federated core and [DP factories](https://www.tensorflow.org/federated/api_docs/python/tff/aggregators/DifferentiallyPrivateFactory), [secure aggregation](https://www.tensorflow.org/federated/tutorials/tuning_recommended_aggregators) (server sees only the sum; clipping/discretization required), [distributed DP](https://research.google/blog/distributed-differential-privacy-for-federated-learning/) (local clipping + noise + SecAgg), [verifiable DP averaging](https://ar5iv.labs.arxiv.org/html/2006.07218), [BVDFed Byzantine-resilient verifiable aggregation](https://academic.hep.com.cn/fcs/EN/10.1007/s11704-023-3142-5), and [Rényi-DP verifiable homomorphic aggregation](https://eprint.iacr.org/2026/1376).

Adoption: `effect federated<Round>` describes a round as client-local tensor computation → mergeable aggregation → shared-only post-processing. `shared-state-factor-check` proves the factorization theorem for the round's dataflow; `aggregation-mergeability` proves the merge function's algebraic law; `secagg-lower` maps integer-clipped/discretized updates to `mpc<PartySet>` (§17.6) with a proof that no individual update is revealed; `ddp-account` composes local `dp<ε,Metric>` budgets (§20.6) using Rényi accounting with the `Privacy` grade; `verifiable-agg-check` and `byzantine-filter-verify` prove aggregation correctness under the declared adversary; `dropout-robust-check` proves the protocol still yields a valid aggregate under the declared dropout bound. `federated-round-check` ties the round to asynchronous multiparty sessions (§17.2) for liveness and fidelity, and `edge<Topology>` (§29.2) supplies placement. `hifed` explores round/privacy/aggregation tradeoffs.

As implemented, a round is the sequence of `std::federated` `Federated` operations (`broadcast train clipUpdates addNoise upload aggregate`), each naming one `Round` configuration, and `account` states the `Budget`. Mergeability is the class `Mergeable` with kernel-proved associativity, commutativity and unit (checked by the class law checker); `secagg-lower` adds generated pairwise-mask code whose cancellation is checked by running it at compile time; `ddp-account` composes the noisy rounds in Rényi DP against the budget.

### 32.2 Fault-tolerant quantum compilation with proof-carrying QEC

FTQC compiler research gives a concrete IR and proof story: [FTQC MLIR dialect](https://arxiv.org/html/2611.13301) with typed logical qubits, syndromes, magic states, and Pauli frames lowering to OpenQASM 3/QIR/Stim/hardware; [full-stack FTQC compilation survey](https://arxiv.org/abs/2609.17465); [parametric proof-carrying compilation for QEC](https://arxiv.org/abs/2611.12985) covering Standard/Flag/Shor/Knill extraction with circuit-level distance guarantees and finite certificates independent of code distance; [dependency-aware surface-code mapping](https://dl.acm.org/doi/full/10.1145/3720416); [qstack compositional FT compilation](https://arxiv.org/html/2605.16595) with callback wrapping for quantum/classical co-transformation; [resource estimation](https://arxiv.org/html/2608.04573v1); [verified/extensible quantum compilers](https://arxiv.org/html/2403.02091); [hardware-aware QCCD syndrome scheduling](https://arxiv.org/html/2508.03914); [QuantEM error-management compiler](https://arxiv.org/html/2509.15505); and a [quantum programming language survey](https://arxiv.org/html/2606.26254).

Adoption: `effect qec<Code>` extends `quantum<Qubit>` (§15.8) with `[[n,k,d]]` code parameters, code family, stabilizer generators, syndrome type, Pauli frame, and decoder interface. Qubits remain `1`-multiplicity, so no-cloning holds. `qec-code-typecheck` validates stabilizer commutation and code parameters; `syndrome-extract-verify` uses finite proof-carrying certificates (§31) to prove circuit-level distance for Standard/Flag/Shor/Knill extraction under declared noise/readout contracts; `distance-proof-check` establishes the distance theorem for all legal distances in the proved family; `pauli-frame-lower` tracks corrections in the frame instead of applying physical gates; `magic-state-plan` schedules non-Clifford factories with `QubitCount`/`Latency` grades; `decoder-interface-check` types the quantum→classical→quantum feedback loop as an effect handler with real-time bounds; `surface-map` performs dependency-aware mapping/routing; `qft-resource-grade` computes logical-qubit, ancilla, factory, and decoder-bandwidth grades. The whole chain is validated by translation validation (§4.5), so an FT transformation cannot silently reduce code distance. `hiftqc` explores code families and schedules.

### 32.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `federated-round-check` | `federated<Round>` | Verifies round protocol/liveness via sessions |
| `shared-state-factor-check` | round dataflow | Proves shared-state factorization |
| `aggregation-mergeability` | merge function | Proves merge algebraic law |
| `secagg-lower` | clipped updates + `mpc` | Lowers to secure sum without exposing individuals |
| `ddp-account` | local DP budgets | Composes ε/δ via Rényi accounting |
| `byzantine-filter-verify` | aggregation + adversary | Proves filtering correctness |
| `verifiable-agg-check` | aggregation proof | Verifies aggregate correctness |
| `dropout-robust-check` | dropout bound | Proves valid aggregate under dropouts |
| `qec-code-typecheck` | `qec<Code>` | Checks stabilizer commutation and parameters |
| `syndrome-extract-verify` | extraction circuits | Proves circuit-level distance with certificates |
| `distance-proof-check` | code family | Proves distance for all legal distances |
| `pauli-frame-lower` | corrections | Tracks corrections in a typed Pauli frame |
| `magic-state-plan` | non-Clifford gates | Schedules magic-state factories with grades |
| `decoder-interface-check` | decoder feedback | Types real-time quantum/classical loop |
| `surface-map` | syndrome circuits + target | Dependency-aware mapping/routing |
| `qft-resource-grade` | FT program | Computes qubit/ancilla/latency/bandwidth grades |


## 33. Competitive-ratio types, typed erasure-coded storage, and language-integrated provenance

This pass adds three final cross-cutting ideas: types that certify competitive ratios against an offline optimum, types that make erasure-coded storage repair-safe and crash-consistent, and provenance as a first-class, unforgeable, verified effect.

### 33.1 Competitive-ratio types for online algorithms

Online algorithms are judged by `ALG(σ) ≤ α·OPT(σ) + β`, not absolute cost. Formal work models them as reactive/weighted automata with regular environment assumptions ([Formal Analysis of Online Algorithms](https://www.cs.huji.ac.il/~ornak/publications/atva11a.pdf)); resource-aware types such as [Liquid Resource Types](https://dl.acm.org/doi/10.1145/3408988) and [TiML](https://people.csail.mit.edu/wangpeng/timl.pdf) prove absolute amortized bounds; [RAST](https://cs-people.bu.edu/ankushd/docs/rast20.pdf) and [probabilistic resource-aware session types](https://doi.org/10.1145/3571259) extend resource reasoning to protocols. Recent work adds [two-sided amortized analysis via ill-typing for lower bounds](https://arxiv.org/html/2611.12925v1), [constant-resource implementations](https://arxiv.org/abs/1801.01896), [online lower bounds via LP duality](https://ilanrcohen.netlify.app/pdfs/OnlineLB.pdf), and a [survey of resource-aware type-system challenges](https://arxiv.org/html/2205.15211v2).

Adoption: `effect online<α, β, U, Lookahead>` carries a competitive ratio, additive term, regular environment language `U`, and lookahead/advice/online mode. `competitive-type-check` proves the relational bound by potential + dual certificates; `lookahead-grade` prevents an `online` implementation from reading future requests; `env-assumption-check` verifies that the workload satisfies the declared regular assumption; `potential-dual-synth` derives potential/dual witnesses with SMT/LP; `prob-competitive-check` handles expected and tail competitive bounds (`Pr[Cost > α·OPT+β] ≤ δ`); `lower-bound-check` uses ill-typing/duality to certify that no better ratio is possible under the stated model. The grades feed the pass manager's cost model (§4.5). `hionline` explores ratios and assumptions.

### 33.2 Typed erasure-coded storage and repair plans

Erasure coding research ([survey, ACM TOS 2024](https://dl.acm.org/doi/full/10.1145/3708994), [cloud storage survey](https://iqua.ece.toronto.edu/papers/junli-survey13.pdf), [regenerating codes overview](https://arxiv.org/abs/1806.04437), [LRCs](https://arxiv.org/abs/1206.3804), [LRC fault-tolerance/locality tradeoffs](https://dl.acm.org/doi/10.1145/3381832), [wide LRCs in Google storage](https://doi.org/10.1145/3626198), [rack-aware repair codes](https://doi.org/10.48550/arxiv.2401.15308), [DoubleR repair layering](https://millyz.github.io/pubs/tos17drc.pdf), [survivable-storage safety/liveness](https://www.pdl.cmu.edu/PDL-FTP/PASIS/CMU-PDL-03-105.pdf), [layered consistent erasure-coded storage](https://doi.org/10.1145/3087801.3087832)) shows that repair bandwidth, locality, cross-rack traffic, and crash consistency are the real costs.

Adoption: `storage<Code, Layout, State>` encodes code parameters (`RS<n,k>`, `LRC<k,l,g>`, `MSR<n,k,d,α,β>`), rack/region layout, and stripe typestate (`Clean → Logged → DataUpdated → ParityPending → Committed → Clean`). `code-param-check` validates constraints (e.g. `n>k`, `d≥k`, locality bounds); `stripe-typestate-check` proves only recoverable states after a crash and exclusive linear ownership of an update; `repair-plan-verify` proves helper sets, locality, and bandwidth bounds for the declared code; `durability-effect-check` tracks `CrossRackTransfer`, `Persist`, and `Repair` effects; `code-select` uses workload/failure statistics with grades to choose RS/LRC/MSR/DoubleR while the type system enforces the selected protocol; `fault-inject-verify` checks recovery under injected crashes and degraded reads. This composes with `pmem` (§16.7) and CRDTs (§17.7).

### 33.3 Language-integrated, unforgeable provenance

Provenance research ([semiring framework](https://dl.acm.org/doi/pdf/10.1145/3034786.3056125), [language-integrated provenance in Links](https://www.stefan-fehrenbach.net/publications/TaPP2015FehrenbachC.pdf), [PPDP language-integrated provenance](https://dl.acm.org/doi/10.1145/2967973.2968604), [trace-analysis provenance](https://www.stefan-fehrenbach.net/publications/DBPL2019FehrenbachC.pdf), [Coq formalization](https://dl.acm.org/doi/10.1145/3437992.3439920), [ProvSQL Lean formalization](https://provsql.org/lean/), [Reservoir provenance library](https://reservoir.lean-lang.org/@PierreSenellart/provenance), [core calculus for provenance](http://www.khoury.northeastern.edu/home/amal/papers/coreprov.pdf), [ProvSQL system](https://ar5iv.labs.arxiv.org/html/2504.12058), [GProM](https://www.cs.uic.edu/~bglavic/dbgroup/projects/gprom.html), [ProQL](https://www.cis.upenn.edu/~zives/research/proql.pdf), [Haskell integration](https://doi.org/10.22152/programming-journal.org/2018/2/11)) gives a formal, query-rewrite-based account of where data came from.

Adoption: `effect lineage<K, V>` where `K` is a provenance semiring (Boolean, counting, tropical, `Why[X]`, `Which[X]`) and `V` the value domain. `provenance-type-check` attaches provenance types to data; `forgery-prevent` ensures provenance cannot be modified or fabricated by user code (the Links type-system principle); `semiring-law-check` proves the semiring/monus laws required by the annotated algebra; `query-rewrite-verify` proves that high-level provenance queries erase to correct relational algebra (the Coq/Lean adequacy results); `trace-provenance-lower` implements user-defined provenance by self-tracing (DBPL 2019); `lineage-query-plan` treats provenance graphs/circuits as first-class queryable data with cost models; `provenance-store-opt` compresses and indexes provenance without changing its semantics. `hilineage` explores lineage queries and storage.

### 33.4 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `competitive-type-check` | `online<α,β,U,L>` | Proves relational competitive bound with potential/dual |
| `lookahead-grade` | lookahead/advice annotations | Prevents future-request use in online mode |
| `env-assumption-check` | request trace vs `U` | Verifies regular workload assumption |
| `potential-dual-synth` | online state | Synthesizes potential/dual witnesses |
| `prob-competitive-check` | randomized online program | Proves expected/tail competitive bounds |
| `lower-bound-check` | model + ill-typing | Certifies optimal-ratio lower bound |
| `code-param-check` | `storage<Code,…>` | Validates code parameters and constraints |
| `stripe-typestate-check` | stripe state machine | Proves crash-recoverable update protocol |
| `repair-plan-verify` | helper sets + code | Proves locality/bandwidth repair bounds |
| `durability-effect-check` | storage effects | Tracks persist/cross-rack/repair assumptions |
| `code-select` | workload + grades | Chooses RS/LRC/MSR/DoubleR with enforced protocol |
| `fault-inject-verify` | crash scenarios | Verifies recovery under injected faults |
| `provenance-type-check` | `lineage<K,V>` | Types provenance-annotated values |
| `forgery-prevent` | provenance types | Rejects modification/fabrication of provenance |
| `semiring-law-check` | provenance semiring | Proves required algebraic laws |
| `query-rewrite-verify` | provenance query | Proves correct erasure to relational algebra |
| `trace-provenance-lower` | user-defined provenance | Lowers to self-tracing implementation |
| `lineage-query-plan` | provenance graphs | Plans/indexes lineage queries |
| `provenance-store-opt` | provenance store | Compresses/indexes without semantic change |


## 34. Lawful compressed data types and certified persistent data structures

This pass adds two representation-level ideas: codecs as lawful, optimizer-visible types, and persistence (historical versions) as type-indexed, structurally shared, certified structures.

### 34.1 Lawful compressed data types

Compression research is systems-heavy but gives a clear PL opportunity: [query optimization in compressed databases](https://dl.acm.org/doi/10.1145/375663.375692), [compressed database implementation/performance](https://dl.acm.org/doi/10.1145/362084.362137), [compressed execution in vectorized engines](https://homepages.cwi.nl/~boncz/msc/2011-AlaLuszczak.pdf), [CodecDB data-driven encoding selection](https://dl.acm.org/doi/10.1145/3448016.3457283), [lightweight compression with fast scans](https://doi.org/10.1145/2771937.2771943), [SBoost SIMD filtering over encoded columns](https://doi.org/10.1145/3211922.3211932), [SIMD-Scan](http://www.vldb.org/pvldb/vol2/vldb09-327.pdf), [bit-manipulation predicate pushdown](https://doi.org/10.1145/3589323), [string dictionary compression](https://link.springer.com/article/10.1007/s00778-020-00620-x), [cost-based integer codec selection](https://dl.acm.org/doi/10.1145/3323991), [direct-operable SIMD bit-slicing](https://arxiv.org/html/2608.26368), [CompressDB direct computing](https://people.iiis.tsinghua.edu.cn/~huanchen/publications/compresseddb-tkde23.pdf), and [computation over compressed structured data / effective entropy](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume06/issue10/16431/DagRep.6.10.99/DagRep.6.10.99.pdf).

Adoption: `Compressed<T, Codec>` is a type with checked codec laws: round-trip `decode(encode x)=x`, canonical inverse `encode(decode y)=y` for canonical `y`, operator preservation `decode(fᶜ(encode x, encode y))=f x y`, predicate preservation `decode(filterᶜₚ(encode col))=filterₚ col`, and composition `encode_B∘encode_A ≡ encode_composed`. `codec-law-check` proves these laws; `compressed-op-verify` certifies every compressed operator against them; `predicate-pushdown-lower` emits SIMD predicate evaluation directly on dictionary/RLE/delta/bit-packed/bit-sliced data; `codec-select` uses data statistics and grades (CodecDB-style) with proof that the selected codec's laws hold; `simd-unpack-schedule` chooses unpacking/packing schedules; `compressed-layout-grade` reports bytes saved and scan throughput; `roundtrip-verify` rechecks encode/decode on generated witnesses; `compressed-store-lower` maps compressed columns into `storage<Code,…>` (§33.2) and `table<Schema>` (§21.4). `hicodec` explores codec choices.

### 34.2 Certified persistent data structures

Persistent (historical-version) structures have a strong proof tradition: [Leroy's persistence notes](https://xavierleroy.org/CdF/2022-2023/index.html), [finger trees (Hinze–Paterson)](https://www.cs.ox.ac.uk/ralf.hinze/publications/FingerTrees.pdf), [certified dependent finger trees in Coq (Sozeau)](https://dl.acm.org/doi/pdf/10.1145/1291151.1291156), [RRB-vectors in a systems language](https://dl.acm.org/doi/10.1145/3110260), [persistent iterators with value semantics](https://dl.acm.org/doi/full/10.1145/3808324), [ghost ownership for Union-Find/persistent arrays in Rust](https://jhjourdan.mketjh.fr/pdf/golfouse2026ghost.pdf), [Verus linear ghost types](https://arxiv.org/abs/2303.05491), [FP² fully in-place functional programming](https://dl.acm.org/doi/10.1145/3607840), and [durable linearizability proofs for a persistent queue](https://doi.org/10.1007/s00165-021-00541-8) (the durability sense of "persistent", kept distinct but integrated via `pmem`, §16.7).

Adoption: `Persistent<DS, Measure>` indexes a structure by its monoidal measure (Sozeau-style), so trees built with different measure functions have different types. `measure-index-check` proves measure coherence; `finger-tree-invariant-check` proves totality, termination, and finger-tree invariants; `structural-sharing-verify` proves path copying shares unchanged substructures and that old versions remain immutable; `persistent-vector-lower` emits RRB-vector-style path copying with transient/batched mutation behind a linear capability; `ghost-ownership-check` admits interior mutability (Union-Find/persistent arrays) only with ghost ownership proofs; `durable-linearizability-check` connects historical persistence to crash persistence via `pmem`; `path-copy-grade` counts copied nodes and sharing ratio; `transient-batch-verify` proves a batched transient phase cannot leak mutable aliases. Because A13 forbids GC/RC, old versions are reclaimed deterministically when their linear version token is dropped or their region is reset — persistence never implies automatic reclamation. `hipersistent` explores structural-sharing tradeoffs.

### 34.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `codec-law-check` | codec laws | Proves round-trip/canonical/operator/predicate/composition laws |
| `compressed-op-verify` | compressed operators | Certifies semantics preservation against codec laws |
| `predicate-pushdown-lower` | predicate + encoding | Emits SIMD filtering directly on encoded data |
| `codec-select` | statistics + grades | Rewrites `store xs` of a constant column to the smallest std::codec encoding (`storeDelta`, `storeRle`) whose round trip is proved (transform) |
| `simd-unpack-schedule` | packed layout + target | Schedules packing/unpacking for vector units |
| `compressed-layout-grade` | codec + access summary | Reports bytes saved and scan throughput |
| `roundtrip-verify` | encode/decode + witnesses | Rechecks round-trip on generated cases |
| `compressed-store-lower` | compressed columns | Maps into storage/table representations |
| `measure-index-check` | `Persistent<DS,M>` | Proves measure coherence |
| `finger-tree-invariant-check` | finger-tree code | Proves totality, termination, invariants |
| `structural-sharing-verify` | version updates | Proves path copying and immutability of old versions |
| `persistent-vector-lower` | persistent vector ops | Emits RRB-style path copying with transient batching |
| `ghost-ownership-check` | interior mutability | Requires ghost ownership proof for shared mutable state |
| `durable-linearizability-check` | pmem + versions | Connects historical persistence to crash persistence |
| `path-copy-grade` | update path | Counts copied nodes and sharing ratio |
| `transient-batch-verify` | transient phase | Proves no mutable alias escapes batching |


## 35. Confidential computing enclaves and typed shader pipelines

This pass adds two final systems surfaces: hardware-protected enclaves with attestation/information-flow types, and GPU shader pipelines with uniformity, geometry, differentiation, and synchronization types.

### 35.1 Typed trusted execution environments

TEE research spans languages and formal foundations: [HasTEE](https://abhiroop.github.io/pubs/HasTEE_SGX.pdf) (Haskell DSL, type-directed partitioning, IFC), [HasTEE+](https://arxiv.org/html/2401.08901v1) (tierless confidential cloud, remote attestation architecture, dynamic IFC preventing explicit and implicit leaks), [JE enclave annotations with a sound security type system](https://aaxiyao1823.github.io/assets/pdf/papers/2021_Language-Support-for-Secure-Software-Development-with-Enclaves.pdf), [Rust-SGX memory safety](https://dl.acm.org/doi/epdf/10.1145/3319535.3354241), [attestation mechanisms demystified (EPID/group signatures)](https://arxiv.org/html/2206.03780v2), [MATEE multimodal attestation](https://fis.tu-dresden.de/portal/en/publications/matee-multimodal-attestation-for-trusted-execution-environments(ef7d5a90-e0f4-4b1c-b8a4-e1a049fb4d37).html), [attack-tolerant attestation under side channels](https://www.diva-portal.org/smash/get/diva2:1607328/FULLTEXT01.pdf), [WaTZ: TrustZone + Wasm + verified attestation](https://arxiv.org/html/2206.08722v1), [TAP formal foundation for secure remote execution](https://eprint.iacr.org/2017/565.pdf), [Komodo verified enclave monitor](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/10/komodo.pdf), [FUTEE unified cross-TEE framework](https://lab.iisec.ac.jp/~suzaki_lab/PDF/DSN-HAP26-Pr%C2%B4evost.pdf), [DFLATE distributed TEE IFC](https://doi.org/10.1109/csf.2019.00028), and [nested enclaves in confidential VMs](https://arxiv.org/abs/2402.11438).

Adoption: `effect enclave<Attestation, IFC>` declares the enclave boundary, attestation evidence type, and information-flow lattice. `enclave-partition-check` infers/validates which code runs inside (HasTEE-style) and rejects ambient host access; `ifc-boundary-check` proves no explicit or implicit leak across the boundary (HasTEE+/JE/DFLATE); `attestation-proof-check` verifies that the measurement binds code hash, toolchain hash, and TEE version (TAP-style); `declassification-verify` proves robust declassification at explicit release points; `tee-attest-lower` emits platform-specific attestation flows with a FUTEE-style unified interface; `side-channel-tee-check` combines §18.6 speculative noninterference with TEE leakage models (MATEE/attack-tolerant work); `tee-unify-lower` targets SGX/TrustZone/SEV-SNP through one checked interface; `nested-enclave-check` handles enclaves inside confidential VMs. This composes with `sfi<LFI>` (§15.6), `cap<...>` devices (§3.8), and SLSA provenance (§20.1). `hitee` explores partition/attestation designs.

### 35.2 Typed shader and graphics pipelines

Shader/GPU language research: [WGSL spec](https://www.w3.org/TR/WGSL/) (static typing, limited conversions), [Gator geometry types](https://www.cs.cornell.edu/~asampson/media/papers/gator-oopsla2020-preprint.pdf) (coordinate frames, point vs direction), [Slang](https://doi.org/10.1145/3197517.3201380) (higher-level shading language and compiler services), [SLANG.D](https://research.nvidia.com/labs/rtr/publication/bangaru2023slangd/bangaru2023slangd.pdf) (differentiable type system, forward/reverse gradients, control flow, higher-order differentiation, checkpointing), [Hesper/Verilean](https://github.com/Verilean/hesper/) (Lean-based verified AD lowering to WGSL/PTX), [WGSL uniformity analysis](https://dl.acm.org/doi/full/10.1145/3808331), [producer-consumer barrier verification](https://cs.stanford.edu/people/sharmar/pubs/weft.pdf), [Kuiper: dependent types + separation logic for GPUs](https://dl.acm.org/doi/pdf/10.1145/3808280), [ShaDiv divergence-aware back-end testing](https://dl.acm.org/doi/full/10.1145/3729305), [DarthShader fuzzing](https://arxiv.org/abs/2409.01824), [metamorphic shader fusion](https://ieeexplore.ieee.org/document/10172737/), [TypeShade numeric checks](https://typeshade.dev/guide/checks/), [GPU bounds-check optimization](https://urresearch.rochester.edu/fileDownloadForInstitutionalItem.action?itemFileId=196096&itemId=39779), and [verified-gpu artifacts](https://github.com/bkase/verified-gpu).

Adoption: `shader<Stage, Geometry, Uniformity>` types each pipeline stage with coordinate frame and uniformity level. `uniformity-check` enforces WGSL-style rules so barriers are not control-divergent; `geometry-type-check` prevents coordinate-frame and point/direction mixups (Gator); `shader-ad-type-check` implements SLANG.D-style differentiable typing, reusing `ad<Mode>` (§23.4) with checkpointing; `barrier-sync-verify` proves named-barrier producer-consumer correctness; `warp-divergence-check` bounds divergence grades for warp-level code; `shader-numeric-check` validates f32/f64 rounding and reproducibility against §30.1-style FP refinements; `shader-fusion-metamorphic` and `shader-backend-fuzz` apply §25.3 relations and fuzzing to shader translators/backends. Shader compilation targets the `gpu` class (§17) and reuses SIMD/vector lowering. `hishader` explores stages and layouts.

### 35.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `enclave-partition-check` | enclave annotations | Validates partition and rejects ambient host access |
| `ifc-boundary-check` | flow lattice + boundary | Proves no explicit/implicit leak across TEE edge |
| `attestation-proof-check` | evidence + hashes | Verifies code/toolchain/version measurement binding |
| `declassification-verify` | release points | Proves robust declassification |
| `tee-attest-lower` | attestation spec | Emits platform attestation flows via unified interface |
| `side-channel-tee-check` | speculation + TEE leakage | Proves side-channel noninterference |
| `tee-unify-lower` | unified TEE interface | Lowers to SGX/TrustZone/SEV-SNP |
| `nested-enclave-check` | VM/enclave nesting | Validates nested attestation chains |
| `uniformity-check` | shader control flow | Enforces WGSL uniformity/barrier rules |
| `geometry-type-check` | coordinate frames | Rejects point/direction/frame mixups |
| `shader-ad-type-check` | differentiable shader | Types and lowers forward/reverse gradients |
| `barrier-sync-verify` | named barriers | Proves producer-consumer synchronization |
| `warp-divergence-check` | warp control flow | Bounds divergence grades |
| `shader-numeric-check` | FP refinements | Validates rounding/reproducibility |
| `shader-fusion-metamorphic` | shader transformations | Applies metamorphic fusion relations |
| `shader-backend-fuzz` | translator/backend | Differential + metamorphic fuzzing |


## 36. Sound mixed-precision quantization and typed distributed DNN parallelization

This pass adds compiler-correctness and typed-planning support for two ML systems concerns: reducing numeric precision with proved error bounds, and partitioning training/inference across devices with proved schedules.

### 36.1 Sound mixed-precision quantization

Quantization research now includes sound automated compilation and formal verification: [Sound Mixed Fixed-Point Quantization of Neural Networks](https://dl.acm.org/doi/full/10.1145/3609118) (MILP bit-width allocation with guaranteed roundoff bounds and overflow freedom), [QEBVerif](https://arxiv.org/abs/2212.02781) (quantization error bound verification, sound/complete/efficient), [QVIP](https://arxiv.org/html/2212.11138) (ILP-based QNN verification with robustness radius), [bit-precise MILP verification](https://www.cse.iitk.ac.in/users/swarnendu/files/papers/milp-emsoft22.pdf), [classification-guaranteed quantization](https://doi.org/10.1145/3763118), [ARQ certifiably robust mixed precision](https://dl.acm.org/doi/10.1145/3832266), [precision-aware safe CPS](https://doi.org/10.1109/les.2024.3444004), and hardware-aware selection ([HAQ](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.pdf), [OHQ](https://arxiv.org/abs/2309.01945), [CONQuER with IREE + online calibration](https://arxiv.org/html/2607.25884), [FINN-GL for FPGA LSTMs](https://arxiv.org/html/2506.20810), [layerwise error attribution](https://arxiv.org/abs/2610.09877)).

Adoption: `Quantized<T, Bits, Format, ε>` is a refinement type carrying bit width, numeric format, and an error bound. `bitwidth-alloc` solves an MILP over per-layer widths under `ε`, latency, and energy grades; `overflow-freedom-verify` proves no fixed-point overflow; `quant-error-bound` proves the roundoff/error bound with QEBVerif-style certificates; `qnn-verifier-lower` lowers robustness queries to ILP/MILP (QVIP); `hw-quant-select` uses measured hardware feedback in the CONQuER/HAQ spirit, with the model artifact hashed into the build; `classification-preserve-check` proves the quantized network returns the same classification as the floating-point reference where required; `certified-robust-quant` preserves the NN robustness certificate (§23.4) under quantization (ARQ); `precision-cps-check` discharges precision-aware safety obligations for CPS controllers. `hiquant` explores bit-width/error/cost tradeoffs.

As implemented, a `std::nn` `Quantization` target names a network, its input range, samples, a storage budget, a tolerance and an accumulator width. `bitwidth-alloc` chooses 4, 8 or 16 bits per dense layer (least storage within the tolerance), proves the error bound by exact integer interval analysis, generates the `QNetwork` whose weights are `std::quantized` codes, and replaces `infer target x` by `qforward`; the checks prove accumulator ranges, class preservation on the samples and robustness of the quantized network; `qnn-verifier-lower` emits the `qnn-milp` artifact; `precision-cps-check` checks a `Controller` loop state by state with its gain quantized.

### 36.2 Typed distributed DNN parallelization

Compiler work on distributed training: [Concerto](https://dl.acm.org/doi/pdf/10.1145/3669940.3707223) (communication as resource-constrained scheduling with overlap), [DeepCompile](https://arxiv.org/html/2504.09983v2) (profiling-guided passes inserting/reordering/removing collectives and memory ops), [compiler-driven model parallelism](https://arxiv.org/abs/1906.08168), [Piper](https://proceedings.neurips.cc/paper_files/paper/2021/file/d01eeca8b24321cd2fe89dd85b9beb51-Paper.pdf) (multidimensional planner), [GraphPipe DAG stages](https://arxiv.org/html/2406.17145), [OctoPipe co-optimizing partition/placement/schedule](https://arxiv.org/html/2509.23722v3), [FlexPipe programmable schedules](https://arxiv.org/abs/2510.05112), [AdaPipe adaptive recomputation](https://dl.acm.org/doi/pdf/10.1145/3620666.3651359), [PipeDream](https://arxiv.org/abs/1806.03377), [PipeThreader software-defined pipelining](https://www.usenix.org/system/files/osdi25-cheng.pdf), [cross-mesh resharding](https://arxiv.org/abs/2211.05322), and [practical performance lower bounds for pipelined inference](https://proceedings.mlr.press/v235/archer24a.html).

Adoption: `parallel<Plan>` describes stage partitioning, device placement, micro-batch schedule, recomputation, resharding, and communication overlap as one typed plan. `stage-partition` cuts the computation DAG into stages with load-balance proofs; `device-place` assigns stages to devices with locality/bandwidth grades; `microbatch-schedule` emits a schedule and proves no deadlock (sessions, §17.2); `comm-overlap` hides communication under independent computation while preserving dependencies; `reshard-lower` emits cross-mesh resharding with typed layouts; `recompute-place` inserts activation recomputation with memory/latency grades; `bubble-bound` computes a pipeline-bubble lower bound and proves the produced schedule is within the declared factor of optimal; `parallel-plan-verify` checks the whole plan against the original computation graph via translation validation. `hiparallel` explores plans.

As implemented, plans are computed for `std::parallel` `Workload` constants; the planning passes record their plans in the manifest (there is no code for them to change), `bubble-bound` rejects a workload whose 1F1B lower bound exceeds its `maxBubble`, and `parallel-plan-verify` validates the plan and its layout changes.

### 36.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `bitwidth-alloc` | `Quantized<T,…>` + grades | MILP allocation of per-layer bit widths |
| `overflow-freedom-verify` | fixed-point ranges | Proves no overflow on all inputs |
| `quant-error-bound` | quantized ops | Proves roundoff/error bounds with certificates |
| `qnn-verifier-lower` | robustness queries | Lowers to ILP/MILP verification |
| `hw-quant-select` | measured feedback | Selects precision policy against hashed model artifact |
| `classification-preserve-check` | FP vs QNN | Proves classification preservation where required |
| `certified-robust-quant` | robustness cert + quantization | Preserves robustness under precision reduction |
| `precision-cps-check` | controller + precision | Discharges precision-aware CPS safety proof |
| `stage-partition` | computation DAG | Partitions into balanced stages with proofs |
| `device-place` | stages + topology | Assigns devices with locality/bandwidth grades |
| `microbatch-schedule` | stage graph | Emits deadlock-free micro-batch schedule |
| `comm-overlap` | dependencies + comm | Overlaps communication with independent compute |
| `reshard-lower` | tensor layouts | Emits typed cross-mesh resharding |
| `recompute-place` | activation graph | Inserts recomputation with memory/latency grades |
| `bubble-bound` | schedule + lower bound | Proves bubble factor against optimal bound |
| `parallel-plan-verify` | plan + original graph | Translation-validates the full parallel plan |


## 37. WasmFX stack switching and effect handlers all the way down

This pass closes a long-standing gap in the stack: a low-level, typed target for control effects, so algebraic effects, async/await, generators, and coroutines need not be compiled by whole-program CPS transforms.

### 37.1 WasmFX / typed continuations as a control-effect target

WasmFX began as effect handlers for Wasm and is now standardising as **stack switching** with typed continuations: [Continuing WebAssembly with Effect Handlers (OOPSLA 2023)](https://dl.acm.org/doi/10.1145/3622814) (typed continuations, formal spec, soundness, Wasmtime prototype), [WasmFX explainer/core spec](https://wasmfx.dev/specs/explainer/), [stack-switching CG slides (2025)](https://effect-handlers.org/talks/stack-switching-wasmcg-feb2025.pdf), [WasmFX status in Wasmtime (2025)](https://effect-handlers.org/talks/wasmfx-waw2025.pdf), [Cranelift stack-switching support PR #11003](https://github.com/bytecodealliance/wasmtime/pull/11003), [Wasmtime tracker](https://github.com/bytecodealliance/wasmtime/issues/10248), and the 2026 formal treatment [Iris-WasmFX (PLDI 2026)](https://dl.acm.org/doi/10.1145/3808271) (mechanised WasmFXCert, type safety, Iris program logic, verified coroutine/generator library).

Adoption: when targeting `wasm32-wasi`/`wasm64-wasi`, `wasmfx-lower` compiles HILANG effect handlers and structured concurrency (§21.1, §27) to WasmFX `cont.new`/`suspend`/`resume`/`cont.drop` rather than whole-program CPS. `cont-type-check` verifies continuation-reference types against the effect row; `resume-linearity` enforces that one-shot continuations are resumed exactly once and multi-shot resumptions are declared with a `MultiShot` grade (QTT again, A5); `stack-switch-verify` uses an Iris-WasmFX-style program logic to prove handler/coroutine correctness; `wasmfx-runtime-select` checks the target engine's supported feature subset and rejects unsupported constructs (e.g. engines without `resume.throw`, continuation deallocation, or GC integration for continuation refs). Evidence translation (§4.4) remains the default for native targets; WasmFX is an additional backend path, validated by the same translation validation (§4.5).

### 37.2 Effect handlers all the way down

[AsmFX / Effect Handlers All the Way Down (2026 draft)](https://homepages.inf.ed.ac.uk/slindley/papers/asmfx-draft-february2026.pdf) explores direct machine-level support for deep, shallow, and parameterised handlers with multi-shot resumptions. HILANG adopts the *design principle*: effect operations are not an afterthought layered on the ISA; the compiler may choose a hardware/runtime representation (evidence dictionary, CPS join point, WasmFX continuation, or AsmFX-style handler instruction) based on the handler shape and target features. `asmfx-explore` models this choice as a cost/grade decision, and `handler-repr-select` records the choice in the manifest so it is auditable. Deep handlers become stack-switching scopes; shallow handlers become explicit continuation values; parameterised handlers carry their parameters in the capability/effect dictionary; multi-shot handlers require a `MultiShot` grade and a proof that resuming does not duplicate linear resources.

### 37.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `wasmfx-lower` | effect handlers + wasm target | Emits typed continuations/stack switching |
| `cont-type-check` | continuation refs + rows | Verifies continuation type against effect row |
| `resume-linearity` | multiplicity on continuations | Enforces one-shot/multi-shot resume discipline |
| `stack-switch-verify` | handler/coroutine code | Proves correctness in an Iris-WasmFX-style logic |
| `wasmfx-runtime-select` | target feature subset | Selects/validates supported WasmFX operations |
| `handler-repr-select` | handler shape + target | Chooses evidence/CPS/WasmFX/AsmFX representation |
| `multishot-grade-check` | multi-shot declarations | Proves no linear resource duplication on resume |
| `asmfx-explore` | machine target | Models direct handler-support tradeoffs |


## 38. Mixed-criticality real-time types and algebraic stream-rate types

This pass adds two final temporal disciplines: typed criticality/deadline contracts for mixed-criticality systems, and algebraic rate/buffer/backpressure types for asynchronous streams.

### 38.1 Mixed-criticality real-time contracts

Mixed-criticality and real-time PL research: [specification framework for mixed-criticality scheduling protocols](https://dl.acm.org/doi/full/10.1145/3765522) (rely-guarantee, timebands, modes/faults/environment), [rely-guarantee specification of mixed-criticality scheduling](https://arxiv.org/abs/2012.01493), [extending rely-guarantee to real-time scheduling](https://ar5iv.labs.arxiv.org/html/2312.00171), [survey of mixed-criticality systems](https://www-users.york.ac.uk/~rd17/papers/CSURreviewMCS.pdf), [formal workload/certification model](https://inria.hal.science/hal-00643942/PDF/MixedCriticality-journal.pdf), [typed assembly language for real-time](https://ckirsch.github.io/publications/conferences/EMSOFT04-TALForRealTimePrograms.pdf) (path-insensitive deadlines), [resource bound certification](https://www.cs.cmu.edu/~crary/papers/1999/res/res.pdf), [distributed schedule carrying code](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2004/Archive/CSD-04-1360.pdf), [timing enforcer contract verification](http://sigada.org/conf/hilt2016/paper-Chaki.pdf), [VeriRT end-to-end real-time verification](https://dl.acm.org/doi/10.1145/3704897), [synchronous programming with refinement types](https://dl.acm.org/doi/full/10.1145/3674657), [hybrid synchronous refinement types](https://dl.acm.org/doi/10.1007/978-3-032-28079-4_21), and [DART verified adaptive real-time systems](https://www.sei.cmu.edu/projects/verifying-distributed-adaptive-real-time-dart-systems/).

Adoption: `criticality<Level, Deadline, Mode, CertSet>` attaches a criticality level, deadline, execution mode, and certification set to tasks. `criticality-level-check` proves a low-criticality component cannot violate a high-criticality contract; `rely-guarantee-verify` discharges scheduler/environment assumptions and task obligations in a timeband-style logic; `deadline-path-check` enforces TAL-for-real-time path-insensitive deadlines; `mode-transition-verify` proves safe transitions between nominal/degraded modes with known overrun behavior; `timing-enforcer-verify` checks CPU-budget enforcement code against its contract; `schedule-carry-lower` emits a schedule-carrying artifact (Giotto/VeriRT style) whose proof travels with the binary; `hybrid-sync-refine` extends §18.1 synchronous effects with hybrid ODE/zero-crossing refinements; `cert-evidence-gen` packages evidence for multiple certification authorities (§26.2). `hirt` explores schedules and modes.

### 38.2 Algebraic stream-rate and backpressure types

Stream-rate research: [KARate: algebraic theory of stream rates (2026)](https://escholarship.org/uc/item/4rm8848b) (regular-language rate limits, rate-mismatch inclusion, bounded-buffering relation `≤[δ]`, fishman DSL), [Rate Types for Stream Programs (OOPSLA 2014)](https://dl.acm.org/doi/10.1145/2660193.2660225) (throughput ratio/natural rate, time/parallelism-aware semantics), [Stream Types (PACMPL)](https://dl.acm.org/doi/10.1145/3656434) (ordered bunched implication for deterministic distributed streams), [Reactive Streams backpressure spec](https://www.reactive-streams.org/), [clock calculi](https://www.di.ens.fr/~pouzet/cours/mpri/cours6/clock-calculus.pdf), [clocks as first-class abstract types](https://www.di.ens.fr/~pouzet/bib/emsoft03.pdf), [bounded-space higher-order FRP with linear types](https://www.cl.cam.ac.uk/~nk480/popl074-krishnaswami.pdf), [type-directed collection bounding](https://arxiv.org/abs/1810.10443), [Flo progressive stream semantics](https://arxiv.org/pdf/2411.08274), [async modal FRP](https://doi.org/10.46298/jfp.17791), and [overflow strategies](https://pekko.apache.org/docs/pekko/current/stream/operators/Source-or-Flow/buffer.html).

Adoption: `stream<Rate, Buffer, Clock>` types an asynchronous stream with a KARate-style rate language, a bounded buffer `Buffer ≤ δ`, and a clock. `rate-inclusion-check` decides rate mismatch via regular-language inclusion; `buffer-bound-verify` proves the `≤[δ]` bounded-buffering relation (composing with §33.1 online grades); `backpressure-lower` emits non-blocking backpressure signals (Reactive Streams semantics) rather than unbounded queues; `clock-calc-check` checks logical clocks (§18.1 synchronous effects); `space-bound-check` uses linear types to bound the dataflow graph (bounded-space FRP); `collection-bound-verify` proves reactive collection length bounds; `stream-composition-check` composes streams via ordered bunched-implication laws; `overflow-strategy-verify` proves the declared strategy (backpressure/drop/fail) preserves stream contracts. `hirate` explores rate/buffer tradeoffs.

### 38.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `criticality-level-check` | task criticalities | Proves low-criticality isolation |
| `rely-guarantee-verify` | scheduler + jobs | Discharges rely/guarantee timeband obligations |
| `deadline-path-check` | task code + deadlines | Enforces path-insensitive deadline proof |
| `mode-transition-verify` | mode declarations | Proves safe nominal/degraded transitions |
| `timing-enforcer-verify` | budget enforcement code | Verifies CPU-budget contract |
| `schedule-carry-lower` | verified schedule | Emits schedule-carrying artifact |
| `hybrid-sync-refine` | synchronous + hybrid spec | Extends refinement types to ODE/zero-crossing |
| `cert-evidence-gen` | cert sets | Packages multi-authority certification evidence |
| `rate-inclusion-check` | rate languages | Decides rate mismatch inclusion |
| `buffer-bound-verify` | buffer + rates | Proves bounded-buffering relation |
| `backpressure-lower` | stream edges | Emits non-blocking backpressure protocol |
| `clock-calc-check` | stream clocks | Checks clock calculus |
| `space-bound-check` | dataflow graph | Linear-type space bound |
| `collection-bound-verify` | reactive collections | Proves length bounds |
| `stream-composition-check` | stream combinators | Checks ordered bunched-implication laws |
| `overflow-strategy-verify` | overflow policy | Proves contract preservation on overflow |

On HILANG a system is `std::rt` data under the effect `RealTime`: `RtTask`s (level, period, constrained deadline, LO and HI WCETs, path costs, enforcer budget), the `Scheduler` (`FixedPriority`, analysed with AMC-rtb under deadline-monotonic priorities, or `EdfVd`, Baruah et al.'s test with virtual deadlines x·D), arrivals, `Mode`s and transitions, `Crossing`s, `Channel`s (rates, initial tokens, capacity, `Block`/`DropOldest`/`Fail`, lossless), `Clock`s, syncs and a memory bound; every check rejects at the task, channel, clock or operation it concerns. `schedule-carry-lower` writes the hyperperiod table (`--emit rt-schedule`), re-validated against every job's release, budget and deadline; `cert-evidence-gen` the evidence (`--emit rt-evidence`); `backpressure-lower` adds `a_b_accepts` and `a_b_offer` per channel (kernel re-admitted).



## 39. Measure-theoretic probabilistic compilation and sound inference

This pass deepens `prob<Dist>` (§15.8) into a fully semantic, proof-carrying probabilistic stack: programs denote s-finite kernels, inference transformations preserve those denotations, and gradients of expectations are compiled soundly.

### 39.1 Semantic foundation

Probabilistic programs are best modelled as measures/kernels: [commutative semantics for probabilistic programming (ESOP 2017)](https://www.cs.ox.ac.uk/people/samuel.staton/papers/esop2017.pdf) characterises program denotations as **s-finite kernels** (countable sums of finite kernels) and shows that independent probabilistic effects can be reordered because data flow, not control flow, is meaningful; [higher-order semantics with continuous distributions and soft constraints](https://arxiv.org/abs/1601.04943) uses quasi-Borel/synthetic measure theory; [denotational validation of higher-order Bayesian inference](https://dl.acm.org/doi/10.1145/3158148) validates SMC/MCMC-style inference; [Rocq formalization of s-finite kernels in dependent type theory](https://dl.acm.org/doi/full/10.1145/3732291) mechanises measure/integration for a first-order probabilistic language; [CoreDPPL](https://arxiv.org/html/2503.13970) combines probability, differentiation, and ODE solving with soundness in Agda.

Adoption: `prob<Measure, Kernel>` refines the earlier effect with a typed measure space and s-finite kernel denotation in Core. `measure-kernel-typecheck` checks that every `sample`, `observe`, soft constraint, and recursive probabilistic construct denotes an s-finite kernel (reusing §18.5 guarded coinduction for infinite traces); `commutative-verify` proves that reordering independent probabilistic effects preserves the kernel denotation, enabling optimizer passes to commute samples safely; `bayesian-sep-verify` supplies [Bayesian separation logic](https://dl.acm.org/doi/10.1145/3776696) assertions for updating, unnormalized/conditional distributions, conjugate priors, and improper priors.

As implemented, models are HILANG functions performing `std::dist`'s `Prob` (`sample`, `observe`, `condition`, `score` over finite `Dist`s) and inference is a handler: `enumerate` (exact, multishot), `importance` (likelihood weighting), `derivative` (dual numbers). A model returns any first-order value (numbers, Booleans, strings, constructors applied to them, such as `std::fair`'s `Decision`); its outcomes are compared structurally, and `@[posterior(v, lo, hi)]` applies only to a model with a numeric result. The passes run the model's own CORE with exact rational weights and compile straight-line models to factor graphs. `measure-kernel-typecheck` rejects a draw from a non-distribution, an observation outside the support and zero evidence; `commutative-verify` rejects a model with an effect besides `Prob` and checks every elimination order; `bayesian-sep-verify` checks `@[independent(x, y)]`; `inference-refinement-check` checks `@[posterior(v, lo, hi)]`; `coredppl-soundness` rejects a program's own `Prob` handler.

### 39.2 Sound gradient and inference compilation

[ADEV (POPL 2023)](https://www.cs.ox.ac.uk/people/samuel.staton/papers/popl2023-adev.pdf) compiles a probabilistic program into one whose expected return is the derivative of the original expectation, with soundness by logical relations over denotations. [Variable elimination via information flow](https://dl.acm.org/doi/10.1145/3656448) factorizes probabilistic computations using an IFC type system; [incremental computation for inference](https://dl.acm.org/doi/10.1145/3808316) compiles to deterministic density functions and incrementally shares repeated evaluations with logical-relation correctness; [stochastic lazy knowledge compilation](https://dl.acm.org/doi/full/10.1145/3729325) gives asymptotically faster exact/approximate discrete inference with locally optimal SMC proposals; [GradInf](https://research.chalmers.se/publication/552632/file/552632_Fulltext.pdf) reduces gradient estimation to inference via coupling/factorization, proved sound denotationally.

Adoption: `adev-lower` reuses `ad<Mode>` (§23.4) but compiles *expected values*, with a logical-relation proof that `E[ADEV(t)] = ∂E[t]/∂θ`; `variable-elim-compile` hoists independent factors using the IFC lattice (§3.8) with a denotation-preservation proof; `incremental-density` applies self-adjusting computation (§15.3) to density evaluation; `lazy-kc-lower` emits a lazy knowledge-compiled circuit for discrete models; `gradinf-transform` turns gradient estimation into inference with a proved coupling; `inference-refinement-check` validates any chosen inference backend against the program's kernel denotation. `hiprob` explores kernels, schedules, and inference backends.

As implemented, `variable-elim-compile` replaces `handle enumerate with f (m args)` with constant arguments by its exact value (variable elimination, checked against enumeration); `lazy-kc-lower` compiles the site with a parameter to the model's polynomial in θ (its knowledge-compiled circuit, Horner form); `adev-lower` replaces `handle derivative with dual (f (m θ))` by the polynomial and its derivative; `gradinf-transform` adds `m_dlogz`, checking ∂θ log Z = E_posterior[score] exactly; `incremental-density` reports enumeration runs against eliminated table entries.

### 39.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `measure-kernel-typecheck` | prob effect + measures | Proves s-finite kernel denotation |
| `commutative-verify` | independent samples | Proves kernel preservation under reordering |
| `bayesian-sep-verify` | Bayesian assertions | Proves update/conditioning properties |
| `adev-lower` | probabilistic program | Compiles sound gradient-of-expectation estimator |
| `variable-elim-compile` | factor graph + IFC | Proves/executes factorized variable elimination |
| `incremental-density` | density function | Incrementally shares repeated evaluations |
| `lazy-kc-lower` | discrete model | Emits lazy knowledge-compiled circuit |
| `gradinf-transform` | gradient query | Reduces to inference via proved coupling |
| `inference-refinement-check` | backend + denotation | Validates inference backend against kernel |
| `coredppl-soundness` | prob + AD + ODE | Discharges combined soundness obligations |


## 40. Verified compilation for coarse-grained reconfigurable arrays

This pass adds a reconfigurable hardware target whose mapping problem is graph-theoretic, and therefore especially amenable to HILANG's proof-carrying approach.

### 40.1 DFG-to-MRRG mapping with proved legality

CGRA compilers map compute-intensive loop kernels represented as data-flow graphs onto processing elements, choosing an initiation interval, schedule, placement, and routes for dependencies through interconnect/registers/memory/recomputation. The problem is NP-complete and typically solved by modulo scheduling plus place-and-route, increasing the initiation interval when mapping fails. Research: [two-year survey of automated CGRA mapping](https://doi.org/10.1109/ipdpsw55747.2022.00118), [mapping-algorithm survey](https://www.sciopen.com/article/10.1007/s11390-026-5611-4), [CGRA-ME unified DFG→MRRG framework](https://janders.eecg.toronto.edu/pdfs/CGRA_ME_ASAP2017.pdf), [graph-minor formulation](https://www.comp.nus.edu.sg/~tulika/TRETS14.pdf), [SPR architecture-adaptive mapping](https://people.ece.uw.edu/hauck/publications/SPR.pdf), [RAMP routing-before-scheduling](https://dl.acm.org/doi/10.1145/3195970.3196101), [CRIMSON randomized iterative modulo scheduling](https://par.nsf.gov/servlets/purl/10206561), [CREPE concurrent scheduling+placement](https://dl.acm.org/doi/10.1109/TPDS.2024.3402098), [PANORAMA divide-and-conquer mapping](https://www.comp.nus.edu.sg/~tulika/DAC22.pdf), [Rewire consolidated routing paradigm (DAC 2025)](https://www.comp.nus.edu.sg/~tulika/DAC25.pdf), and [4D-CGRA branch dimension for control flow](https://www.comp.nus.edu.sg/~tulika/4D-CGRA-ICCAD19.pdf).

Adoption: `target cgra` describes a PE array, interconnect, register files, and memory ports as a typed **modulo routing resource graph (MRRG)**. `dfg-extract` lowers loop kernels from `POLY`/MIR (§13.1, §4.2) into a typed DFG; `mrrg-build` constructs the cycle-by-cycle resource graph from the target description; `ii-select` chooses an initiation interval using grades and randomized/ILP search (CRIMSON-style); `modulo-schedule` and `pe-place` schedule/place nodes (CREPE-style concurrency, RAMP-style routing exploration); `route-lower` emits routes through interconnect/register/memory/recomputation with typed resources; `graph-minor-verify` proves the DFG is a minor of the MRRG, giving a machine-checked mapping legality theorem (GraphMinor-style); `branch-dim-lower` maps mutually exclusive control-flow dataflows into a branch dimension so they share resources safely (4D-CGRA). Every mapping is translation-validated (§4.5), so a placement cannot silently change loop semantics. `hicgra` explores II/placement/routing tradeoffs.

### 40.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `dfg-extract` | loop kernel IR | Lowers to typed data-flow graph |
| `mrrg-build` | CGRA target description | Builds cycle-accurate modulo routing resource graph |
| `ii-select` | DFG + MRRG + grades | Chooses initiation interval with proved feasibility |
| `modulo-schedule` | DFG + II | Schedules operations modulo the interval |
| `pe-place` | schedule + MRRG | Places nodes onto processing elements |
| `route-lower` | placed DFG | Routes dependencies via interconnect/regs/mem/recompute |
| `graph-minor-verify` | DFG + MRRG | Proves DFG is a minor of MRRG |
| `branch-dim-lower` | control-flow DFG | Maps exclusive dataflows into shared branch dimension |

A kernel is the body of one loop iteration written as an `@[cgra]` total function, or `@[cgra(target)]` with `target` a global `std::hw.CgraTarget` value. `graph-minor-verify` rejects a kernel at an operation no processing element of the target executes; `route-lower`'s verified configuration is `--emit cgra`; the other passes record their part of the mapping in the manifest's `domain_reports`.


## 41. Neuromorphic and spiking-neural compilation

This pass adds an event-driven, energy-efficient accelerator class with its own DSL-shaped types and hardware-independent IR.

### 41.1 Typed SNN models and hardware-independent IR

Neuromorphic toolchains: [NeuroComp: cross-platform SNN compiler (ACM TACO)](https://dlnext.acm.org/doi/10.1145/3841639) (unified multi-level loop abstraction, two-stage scheduling, CPU/accelerator/many-core backends), [SNNL: a programming language for SNN development (2026)](https://dsg.tuwien.ac.at/~sd/papers/Journal_paper_2026_S_Dustdar_SNNL.pdf) (separates neuronal dynamics from network topology; IR → equation solving → LLVM IR → target code), [NxTF for Intel Loihi](https://arxiv.org/html/2101.04261) (core distribution, weight sharing, accuracy/energy/time-to-solution), [Darwin-S / DarwinMDL](https://dsg.tuwien.ac.at/team/sd/papers/Zeitschriftenartikel_2022_SD_Darwin.pdf) (hardware-independent SNN intermediate description language), [runtime SNN compilation with Max-Plus performance analysis](https://dl.acm.org/doi/10.1145/3372799.3394364), [Loihi neuron-to-core mapping](https://dl.acm.org/doi/abs/10.1145/3296979.3192371), [DFSynthesizer dataflow synthesis with crossbar/buffer/bandwidth constraints](https://arxiv.org/pdf/2108.2023), [bridging ANN/SNN with a NN compiler](https://dl.acm.org/doi/10.1145/3173162.3173205), [mitigating hardware constraints via pruning/placement](https://arxiv.org/abs/2011.13965), [SNN deployment review](https://ar5iv.labs.arxiv.org/html/2202.08897), [unified neuromorphic assembly layer](https://gr-journals.com/journals/ssc/issues/v1i3/25212), and [NeuMap metaheuristic mapping](https://doi.org/10.3390/s22197248).

Adoption: `snn<Neuron, Synapse, Core>` describes neuronal dynamics (equations), topology (synapses), and target core model. `snn-topology-typecheck` validates connectivity and weight/shape refinements; `neuron-dynamics-typecheck` checks ODE/difference equations using §18.1 synchronous and §38.1 hybrid refinements; `snn-ir-build` emits a DarwinMDL-style hardware-independent IR shared by all backends; `core-map` partitions neurons across cores (SpiNeMap/NeuMap style) with load and memory proofs; `crossbar-fit` proves weights fit crossbar resources after pruning/quantization (reusing §36.1); `spike-route` routes spike events through tile communication with bandwidth grades; `maxplus-timing` computes latency/throughput bounds with Max-Plus Algebra; `neuromorphic-lower` targets a unified assembly layer then a specific backend (Loihi-like many-core, accelerator, or CPU fallback). `hineuro` explores mapping/energy/accuracy tradeoffs.

### 41.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `snn-topology-typecheck` | SNN topology | Validates connectivity and weight refinements |
| `neuron-dynamics-typecheck` | neuron equations | Checks dynamics with hybrid/synchronous refinements |
| `snn-ir-build` | SNN model | Emits hardware-independent SNN IR |
| `core-map` | neurons + core model | Partitions neurons with load/memory proofs |
| `crossbar-fit` | weights + crossbar | Proves resource fit after pruning/quantization |
| `spike-route` | spike graph + topology | Routes events with bandwidth grades |
| `maxplus-timing` | mapped SNN | Computes latency/throughput bounds |
| `neuromorphic-lower` | unified IR | Lowers to Loihi-like/accelerator/CPU backend |


## 42. Analog/mixed-signal and hybrid synchronous compilation

This pass extends the temporal stack to continuous dynamics: ODEs, zero-crossing events, mixed analog/digital circuits, and clock-domain safety.

### 42.1 Hybrid synchronous types and AMS semantics

Hybrid-language research: [Building a Hybrid Systems Modeler on Compilers (Zélus/Scade Hybrid)](https://people.rennes.inria.fr/Albert.Benveniste/pub/ProcIEEE_HybridSystemsModeler_2018.pdf) (ODEs, zero-crossing events, static checking, IR for verification, sequential code generation), [Divide and Recycle: types and compilation for a hybrid synchronous language](https://dl.acm.org/doi/10.1145/1967677.1967687) (non-standard analysis, correct type system), [hierarchical automata hybrid synchronous language](https://dl.acm.org/doi/10.1145/2038642.2038664), [refinement types for hybrid synchronous programs](https://arxiv.org/pdf/2605.04377), [SystemC-A mixed-signal extension](https://digital-library.theiet.org/doi/abs/10.1049/ip-cds%3A20045204), [VHDL-AMS 1076.1 standard](https://ieeexplore.ieee.org/document/8267464) and its [formal analog semantics](https://past.date-conference.com/proceedings-archive/1998/DATE98/PDFFILES/POSTER03.PDF), [aBlox co-design notation](https://www.cecs.uci.edu/~papers/compendium94-03/papers/2002/date02/pdffiles/07e_4.pdf), [AMS reachability verification via hybrid techniques](http://www-verimag.imag.fr/~tdang/Papers/dac04.pdf), [LEMA AMS verification tool](https://collections.lib.utah.edu/dl_files/dc/bb/dcbb837aa4d5dd2f91ef20aca98034227b033044.pdf), [Skalp hardware DSL with clock-domain safety and formal verification](https://github.com/girivs82/skalp), [general-purpose analog acceleration of approximable code](https://sampa.cs.washington.edu/wacas14/papers/yazdanbakhsh-stamant.pdf), and the [DOE analog computing roadmap](https://kalper.net/kp/publication/2024-09-11-doe-analog/2024-09-11-DOE-Analog.pdf).

Adoption: `analog<ODE, Event, Clock>` extends `synchronous<Clock>` (§18.1) with continuous dynamics and zero-crossing events. `hybrid-type-check` validates ODE/automata well-formedness using non-standard-analysis-style discrete/continuous typing; `zero-crossing-verify` proves event detection and solver calls are side-effect free (the Zélus/Scade requirement); `ode-refine-check` reuses §38.1 hybrid refinement types to prove properties over continuous trajectories; `clock-domain-verify` enforces Skalp-style compile-time clock-domain safety and rejects unsafe crossings; `ams-semantic-check` handles VHDL-AMS/SystemC-A style equations and break sets in a formal semantic model; `hybrid-codegen` emits sequential simulation/execution code with proved IR preservation; `reachability-verify` applies hybrid reachability/LEMA-style model checking to AMS circuits; `analog-approx-lower` maps approximable regions to an analog accelerator with error/noise grades (composing §19.5 QoS and §36.1 precision). `hiams` explores hybrid models and solver choices.

### 42.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `hybrid-type-check` | ODE + automata model | Validates discrete/continuous typing |
| `zero-crossing-verify` | event detectors | Proves detection/solver side-effect freedom |
| `ode-refine-check` | continuous spec | Discharges hybrid refinement obligations |
| `clock-domain-verify` | clock domains | Rejects unsafe domain crossings |
| `ams-semantic-check` | AMS equations | Checks formal mixed-signal semantics |
| `hybrid-codegen` | checked model | Emits verified sequential simulation/target code |
| `analog-approx-lower` | approximable code | Lowers to analog accelerator with error grades |
| `reachability-verify` | AMS circuit model | Proves time-domain reachability properties |


## 43. Distributed quantum compilation and quantum-network protocols

This pass extends `quantum<Qubit>`/QEC (§15.8, §32.2) from one processor to a network of QPUs connected by entanglement.

### 43.1 Entanglement-aware distributed compilation

Distributed quantum compilation research: [Optimized Compiler for Distributed Quantum Computing (ACM TQC)](https://dl.acm.org/doi/10.1145/3579367) (dynamic-network-flow model of telegate tasks: entanglement generation, local operations, classical communication; runtime vs entangled-state tradeoffs), [modular DQC compilation framework](https://arxiv.org/abs/2305.02969) (partitioning, local transforms, remote-op scheduling, EPR consumption, TeleGate vs TeleData), [Qoala compilation strategies](https://arxiv.org/abs/2505.06162) and its [multi-level pipeline with MILP qubit-lifetime reduction](https://research.tudelft.nl/en/publications/a-multi-level-compiler-pipeline-for-qoala-quantum-internet-progra/), [RL-based adaptive DQC compiler](https://arxiv.org/abs/2404.17077), [clustering/annealing for heterogeneous QPUs](https://arxiv.org/abs/2508.15267), [topology-aware modular software stack](https://arxiv.org/abs/2609.15728), [entanglement request scheduling in quantum datacenters](https://doi.org/10.1109/mnet.2025.3532847), and [InQuIR formal IR](https://export.arxiv.org/pdf/2302.00267v1.pdf).

Adoption: `effect dqc<Network, EPR>` describes a distributed QPU topology, entanglement resources, and classical communication channels. `dqc-partition` cuts a circuit across QPUs with load/locality proofs; `epr-schedule` allocates entanglement generation/distribution as a network-flow problem with `EPRCost` grades; `telegate-lower` lowers cross-QPU gates to TeleGate/TeleData with classical messages typed as sessions (§17.2); `qubit-lifetime-milp` minimizes qubit lifetimes under precedence constraints (Qoala-style MILP); `topology-map` respects inter/intra-QPU topology and hardware constraints; `network-program-lower` emits Qoala/QNodeOS-style node programs with a multi-level pipeline. Linear QTT multiplicities still enforce no-cloning across the network. `hidqc` explores partitions and entanglement budgets.

### 43.2 Formal quantum-network protocols

Formal protocol languages: [Verification of Distributed Quantum Programs](https://dl.acm.org/doi/fullHtml/10.1145/3517145) (CSP-like language, operational/denotational semantics, Hoare logic; teleportation and non-local CNOT), [PBKAT: a language for quantifying quantum network behavior](https://dl.acm.org/doi/full/10.1145/3763135) (probabilistic/possibilistic reasoning about Bell-pair distribution), [BellKAT: algebraic quantum-network specification (PLDI 2024)](https://swystems.usi.ch/files/BellKAT-PLDI24-long.pdf) (denotational semantics, sound/complete equational theory), and [Distributed Quantum Programming](https://arxiv.org/abs/1001.1722).

Adoption: `dqc-verify` uses the CSP/Hoare-style logic to prove distributed program correctness (including teleportation implementations); `bell-protocol-check` uses BellKAT/PBKAT-style equational/probabilistic laws to verify entanglement-distribution protocols before the compiler schedules them. Protocol laws enter the same e-graph/law-set machinery as §4.5 and §22.4, so network protocols and local compilation share one proof infrastructure.

### 43.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `dqc-partition` | circuit + QPU network | Partitions with load/locality proofs |
| `epr-schedule` | remote gates + network | Schedules entanglement with `EPRCost` grades |
| `telegate-lower` | cross-QPU gates | Lowers to TeleGate/TeleData + typed classical messages |
| `qubit-lifetime-milp` | dependencies | Minimizes qubit lifetimes via MILP |
| `topology-map` | partition + hardware | Maps respecting inter/intra-QPU topology |
| `network-program-lower` | node programs | Emits Qoala/QNodeOS-style multi-level pipeline |
| `dqc-verify` | distributed program | Proves CSP/Hoare correctness |
| `bell-protocol-check` | entanglement protocol | Verifies BellKAT/PBKAT laws |


## 44. Verified cryptographic protocols from model to implementation

This pass closes the gap between abstract protocol proofs and executable protocol code, using dependent types, information-flow types, and symbolic/computational prover bridges.

### 44.1 Symbolic, typed, and computationally sound protocol verification

Protocol-verification research: [OWL: compositional verification via an information-flow type system](https://eprint.iacr.org/2023/473.pdf), [equivalence properties by typing in cryptographic branching protocols](https://www.secpriv.wien/fulltext/publik_270457.pdf), [applied π calculus + ProVerif](https://bblanche.gitlabpages.inria.fr/publications/BlanchetFnTPS16.pdf), [Tamarin for large real-world protocols](https://people.inf.ethz.ch/basin/pubs/tamarinIEEE2022.pdf), [25 years of ProVerif](https://people.irisa.fr/Stephanie.Delaune/PUBLICATIONS/Delaune-lics26.pdf), [decidability/complexity of equivalence properties](https://www.cs.ox.ac.uk/people/vincent.cheval/publis/CKR-scedrov20.pdf), [computational soundness for ProVerif](https://doi.org/10.1007/978-3-642-54792-8_3), [a computationally sound mechanized prover](https://conferences.computer.org/sp/pdfs/sp/2006/06_05_01.pdf), [sound design-to-implementation verification](https://doi.org/10.1109/sp46215.2023.10179325), and the 2026 [sound Tamarin→ProVerif translation](https://dl.acm.org/doi/10.1145/3830454.3832703) enabling comparative analysis.

Adoption: `effect crypto_protocol<Model, Adversary>` declares the attacker model (Dolev–Yao symbolic or computationally sound refinement) and protocol state machine. `protocol-model-typecheck` checks message formats and state transitions against the model; `dy-adversary-check` proves secrecy/authentication under the declared adversary; `ifc-secret-proof` uses OWL-style information-flow types to prove no secret flows to the adversary; `equiv-by-typing` proves observational equivalence properties by typing (branching protocols); `tamarin-proverif-bridge` exports/imports protocol models between provers via a common typed core, reusing the 2026 sound translation; `computational-soundness` discharges the conditions under which symbolic results lift to computational security. `hiproto` explores models and proofs.

### 44.2 Verifying executable protocol code with DY*-style dependent types

[DY* (Euro S&P 2021)](https://ieeexplore.ieee.org/document/9581188) verifies symbolic security of **executable F\* protocol code** using dependent types, SMT, and interactive proofs, modelling Dolev–Yao attackers, global traces, equational theories, dynamic corruption, forward secrecy, and post-compromise security; it proved Signal over unbounded ratcheting rounds. [Project page](https://reprosec.org/dystar/), [verified code](https://github.com/REPROSEC/dolev-yao-star), [tutorial](https://publ.sec.uni-stuttgart.de/bhargavanbichhavatdohosseynikuestersschmitzwuertele-guttmanfest-2021.pdf), [Kerberos case study](https://doi.org/10.18419/opus-17857), and [Alice&Bob → F* translation](https://dl.acm.org/doi/10.1007/978-3-032-20018-1_11) show the model-to-implementation path.

Adoption: `protocol-impl-verify` verifies HILANG protocol implementations — including protocol state machines, message formats, unbounded loops, mutable state, and recursive data — against the same typed model, with linear tokens for keys/session state (A5) and kernel-checked proofs (F19). `fs-pcs-verify` proves forward secrecy and post-compromise security over unbounded protocol rounds, reusing guarded coinduction (§18.5). The result is a single artifact carrying both the abstract protocol proof and the implementation-refinement proof, comparable to our PCC/TAL chain (§16.2) and federated aggregation proofs (§32.1).

### 44.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `protocol-model-typecheck` | protocol spec | Checks message/state well-formedness |
| `dy-adversary-check` | model + adversary | Proves secrecy/authentication |
| `ifc-secret-proof` | IFC labels | Proves no secret leakage to adversary |
| `equiv-by-typing` | branching protocol | Proves equivalence via typing |
| `tamarin-proverif-bridge` | prover models | Translates via typed common core |
| `computational-soundness` | symbolic proof | Discharges computational-lifting conditions |
| `protocol-impl-verify` | executable protocol code | Verifies implementation against model |
| `fs-pcs-verify` | unbounded rounds | Proves forward/post-compromise secrecy |


## 45. Fairness and explainability contracts for decision programs

This pass adds a typed, verifiable account of algorithmic fairness, reusing the relational/probabilistic machinery already in the language.

### 45.1 Fairness as a relational probabilistic contract

Fairness research: [Fairness-Aware Programming](https://pages.cs.wisc.edu/~aws/papers/fat19.pdf) (declarative fairness expectations plus runtime monitors), [Fairness as a Program Property](https://arxiv.org/abs/1610.06067) (relational probabilistic postcondition over similar inputs), [FairSquare: probabilistic verification of program fairness](https://doi.org/10.1145/3133904), [Justicia: stochastic SAT verification of disparate impact/statistical parity/equalized odds over a distribution](https://ojs.aaai.org/index.php/AAAI/article/download/16925/16732), [fairness verification with graphical models](https://doi.org/10.1609/aaai.v36i9.21187), [Monitoring Algorithmic Fairness](https://arxiv.org/abs/2305.15979) (specification language + quantitative event-stream monitors), [systematic fairness requirement specification](https://arxiv.org/abs/2509.20387), [explainable global fairness verification of tree-based classifiers](https://arxiv.org/abs/2209.13179), [explanations for unfairness](https://arxiv.org/abs/2402.10762), [FairXAI taxonomy](https://doi.org/10.36227/techrxiv.24463945.v1), and fairness surveys ([ACM CSUR](https://dl.acm.org/doi/full/10.1145/3616865), [metrics nuances](https://arxiv.org/pdf/2106.00467)).

Adoption: `effect fairness<Metric, Protected, Label, ε, Distribution>` declares a fairness metric (StatisticalParity, EqualizedOdds, Individual), protected attributes, label, tolerance, and the input distribution. `fairness-contract-check` elaborates the contract into a relational probabilistic postcondition (composing §39 probability and §20.6 DP relational reasoning); `relational-prob-post` proves `Pr[P(v) ≠ P(v') | v ≈ v'] < ε` with SMT/probabilistic verification; `distribution-fair-verify` uses Justicia-style stochastic SAT over the declared distribution rather than only test samples; `graphical-fair-check` uses Bayesian-network feature-correlation models where appropriate; `fairness-monitor-gen` emits an event-stream monitor (§19.6 shields / §15.1 contracts) for deployed code whose static proof depends on distribution drift. `hifair` explores metrics, tolerances, and monitors.

As implemented, a population is a `std::dist` model returning a `std::fair` `Decision` with `@[parity(ε)]`/`@[opportunity(ε)]` contracts; the gaps are computed exactly from the model's code, `graphical-fair-check` rejects a prediction depending on the group through the model's data and causal edges except through `@[admissible]` draws, `relational-prob-post` bounds the gap of observed `Audit` decisions with Hoeffding, `fair-pipeline-check` composes `Pipeline` stage gaps, and `fairness-monitor-gen` adds a division-free runtime alarm.

### 45.2 Explainability artifacts and pipeline composition

When verification fails, the compiler must explain why. `sufficient-condition-synth` produces human-readable sufficient conditions for global fairness (tree-classifier style); `unfairness-explain-gen` emits a counterexample/explanation trace distinguishing data bias from model bias (FairXAI style); `fair-pipeline-check` composes preprocessing → training → post-processing → deployment fairness effects so that a guarantee survives the whole ML pipeline (composing §32 quantization, §36 parallelization, §17.6 federated effects); `fairness-grade-report` records ε, metric, distribution hash, and monitor status in the manifest. Explanations are compiler diagnostics (structured JSON + human text), consistent with A1.

### 45.3 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `fairness-contract-check` | fairness effect | Elaborates relational probabilistic contract |
| `relational-prob-post` | program + similar inputs | Proves bounded outcome-disparity postcondition |
| `distribution-fair-verify` | distribution + metric | Stochastic-SAT fairness verification |
| `graphical-fair-check` | feature graphical model | Verifies fairness under correlations |
| `fairness-monitor-gen` | contract + deployment | Emits quantitative runtime fairness monitor |
| `sufficient-condition-synth` | failed proof | Synthesizes readable sufficient conditions |
| `unfairness-explain-gen` | counterexample | Explains cause of unfairness |
| `fair-pipeline-check` | ML pipeline effects | Composes fairness guarantees end to end |
| `fairness-grade-report` | proof + distribution hash | Records fairness manifest fields |


## 46. Typed agent control and prompt-injection-resistant tool use

Since HILANG is authored by agents, the agent/tool boundary is part of the language's own security model. This pass brings the 2025–2026 "capability-safe agent programming" results into the compiler.

### 46.1 Capability-scoped, typed actions

Agent-security research: [Securing Agents With Tracked Capabilities](https://dl.acm.org/doi/full/10.1145/3786335.3813127) (Scala 3 capture checking, local purity, no task-performance loss), [Language-Based Agent Control / LBAC](https://arxiv.org/html/2605.12863v2) (agent-generated programs must typecheck before execution; filesystem/I/O sandboxing, provenance, IFC, stricter subagents), [Lacuna: safe agents as recursive program holes](https://arxiv.org/html/2605.28617) (typed `agent[T](task)` holes, rejected actions leave environment untouched, compiler diagnostics drive retries), [Authority Is Not a String](https://arxiv.org/html/2609.08371v1) (capability-scoped harness, no authority from names/text, scoped subagents), [CaMeL: defeating prompt injections by design](https://arxiv.org/html/2503.18813v2) (separate trusted control/data flow from untrusted tool data; capabilities prevent exfiltration), [Progent privilege DSL](https://arxiv.org/html/2504.11703v2), [PACE provenance-aware capability enforcement at tool-call boundary](https://arxiv.org/abs/2610.01349), [APEX execution-boundary protection](https://arxiv.org/abs/2610.06966), [AgentCap session-bound delegation](https://arxiv.org/abs/2611.00729), [SPILLWAY target admission from typed fields](https://arxiv.org/abs/2611.07222), [reachability-based capability confinement with compositional attacks](https://arxiv.org/abs/2608.30041), [adaptive capability governance](https://arxiv.org/html/2604.11839v2), and [model-as-untrusted-component evaluation with adaptive attackers](https://arxiv.org/abs/2611.11571).

Adoption: `effect agent_action<CapabilitySet, Policy>` types every tool call. `tool-cap-check` enforces capability-scoped tool interfaces (read-only, write, network, payment, file, subagent) with no ambient authority; `action-hole-typecheck` treats model-proposed actions as typed holes checked before any side effect (Lacuna/LBAC), with rejected actions leaving the environment untouched; `flow-separation-check` enforces CaMeL-style separation of trusted task control flow from untrusted tool text; `target-admission-verify` admits destinations only when they originate from the user task, typed fields of read-only tools, or fixed delegation rules (SPILLWAY); `tool-boundary-mediate` applies PACE/APEX-style deterministic mediation immediately before execution; `delegation-scope-check` ensures subagents get strictly narrower, session-bound capabilities (AgentCap); `atomic-action-verify` proves rejected or partially failed actions leave no observable state change; `injection-benchmark-run` runs compositional/RL-generated/persistent attacker suites in `hitest` (§8) rather than only static prompt templates; `capability-governance` allows learned per-task skill sets as *advisories* validated against the static capability policy. `hiagentsec` explores policies and attack surfaces.

### 46.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `tool-cap-check` | tool interface + capabilities | Enforces capability-scoped tool calls |
| `action-hole-typecheck` | model-proposed action | Typechecks before execution, no side effects on rejection |
| `flow-separation-check` | trusted/untrusted flows | Separates task control from tool text |
| `target-admission-verify` | typed destination fields | Admits targets by provenance/delegation rules |
| `tool-boundary-mediate` | tool call + policy | Deterministic pre-execution mediation |
| `delegation-scope-check` | subagent capabilities | Enforces narrower session-bound delegation |
| `atomic-action-verify` | action effects | Proves no observable state on rejection/failure |
| `injection-benchmark-run` | attack suites | Compositional/RL/persistent attacker testing |
| `capability-governance` | learned advisories | Validates adaptive skill sets against policy |

On HILANG the agent is real code under the `std::agent` effect `Agent` (`call ask confirm propose execute commit compensate abort benchmark`), with sessions marked `@[grants(c…)]`, skills `@[skill]` and one `Toolbox` constant. An information-flow analysis over the program's control and data flow (values labelled by the user, the model and untrusted tool output; a program-counter label for conditions; module calls analysed with their arguments' labels) drives the checks: `tool-cap-check` rejects a call outside its session's capabilities, a denied tool or a non-constant tool; `flow-separation-check` a state-changing call whose tool or controlling condition depends on model or untrusted text (prompt injection); `target-admission-verify` a state-changing argument of inadmissible provenance; `action-hole-typecheck` an executed proposal whose kind is unchecked or outside its hole; `delegation-scope-check` a session calling one with more authority, or a cycle; `atomic-action-verify` a path that aborts with uncompensated effects or compensates out of order; `capability-governance` a skill with unapproved capabilities. `tool-boundary-mediate` rewrites every call of a `Confirm` tool that no confirmation guards into `if confirm tool then call … else ""` (kernel re-admitted), and `injection-benchmark-run` runs the agent: every `@[grants]` session is executed by the CORE evaluator with `Agent` answered by a simulated user, tools and model, once benignly and once per payload of a corpus of 384 InjecAgent/AgentDojo-style injections (12 attack families × 8 attacker goals × 4 framings) through untrusted tool output, the model, or both; an attack succeeds when the attacked run performs a state-changing action the benign run does not, and each declared `AttackSuite` (a channel and a threshold) is held to the Wilson 95% upper bound of its measured success rate.



## 47. Typed transactions and verified isolation levels

This pass extends the transactional effects (§33.2 STM) with typed isolation guarantees from databases and transactional memory.

### 47.1 Transaction effects and isolation proofs

Transaction PL/verification research: [High-Level Small-Step Operational Semantics for Transactions](https://homes.cs.washington.edu/~djg/papers/atomsfamily.pdf) (weak vs strong isolation, type-and-effect system separating transaction-local from shared locations), [type-theoretic semantics for transactional concurrency](https://dl.acm.org/doi/10.1145/1481861.1481872) (dependent types + Hoare Type Theory, shared/local state, invariants across atomic sections), [Reasoning about Weak Isolation Levels in Separation Logic](https://dl.acm.org/doi/10.1145/3747515) (read uncommitted/committed/snapshot isolation in Rocq/Iris with an MVCC KV store), [separation-logic isolation derivation](https://arxiv.org/html/2607.15877), [VerIso: Isabelle/HOL isolation guarantees (strict 2PL, TAPIR bug finding)](https://arxiv.org/html/2503.06284), [verifying programs under snapshot isolation via transformation](https://transact2014.cse.lehigh.edu/kuru.pdf), [formal serializability/strict 2PL in Isabelle](https://isa-afp.org/browser_info/current/AFP/Serializable/outline.pdf), [Polygraph isolation verification framework](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/SCCP/SCCP26_1.pdf), [Boomslang practical isolation checking](https://arxiv.org/html/2604.20587), [Vbox black-box serializability verification](https://dl.acm.org/doi/pdf/10.1145/3832190), [TLA-based client-centric isolation validation](https://ir.cwi.nl/pub/30580/30580.pdf), and [hierarchical abstractions for isolation proofs](https://sccp-workshop.github.io/sccp26/papers/SCCP_2026_Ghasemirad_final.pdf).

Adoption: `effect transaction<Isolation, ConflictPolicy>` declares an isolation level (Serializable, Snapshot, ReadCommitted, ReadUncommitted) and conflict policy. `transaction-effect-check` enforces the type-and-effect discipline that separates transaction-local from shared locations (STM-style); `isolation-level-verify` proves the implementation satisfies the declared level using separation logic (Iris/Rocq style) or Isabelle-style proofs; `serializability-proof` discharges conflict-serializability obligations with the formal 2PL/serializability theories; `weak-iso-transform` applies the snapshot-isolation program transformation with a proof that verifying the transform verifies the original; `separation-iso-verify` handles MVCC/weak levels in separation logic; `tla-iso-check` validates client-centric isolation with TLA models; `blackbox-serial-check` checks observed histories with Vbox/Boomslang-style algorithms; `iso-hierarchy-reduce` reuses hierarchical abstractions to avoid per-protocol reproofs; `conflict-policy-check` validates the declared conflict policy against the effect row. `hitx` explores isolation levels and proof obligations.

### 47.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `transaction-effect-check` | transaction effects | Separates local/shared locations |
| `isolation-level-verify` | implementation + level | Proves declared isolation guarantee |
| `serializability-proof` | transaction histories | Proves conflict-serializability |
| `weak-iso-transform` | snapshot-isolation program | Applies proved semantics-preserving transform |
| `separation-iso-verify` | MVCC/weak-isolation code | Separation-logic proof of isolation |
| `tla-iso-check` | client-centric spec | TLA model validation |
| `blackbox-serial-check` | observed histories | Vbox/Boomslang-style serializability check |
| `iso-hierarchy-reduce` | protocol family | Reuses hierarchical abstraction proofs |
| `conflict-policy-check` | policy + effect row | Validates conflict-policy consistency |


## 48. Verified synthesis from examples, sketches, and grammars

This pass turns examples and partial programs into first-class, proof-checked inputs to the compiler, rather than informal hints.

### 48.1 Examples as refinements, grammars as specs

Synthesis research: [Example-directed synthesis: a type-theoretic interpretation (POPL 2016)](https://www.cs.princeton.edu/~dpw/papers/type-synthesis-popl-2016.pdf) treats input/output examples as refinement types and synthesis as proof search, including negative examples from feedback loops; [Type-and-Example-Directed Program Synthesis](https://dl.acm.org/doi/pdf/10.1145/2737924.2738007) gives type soundness and example soundness for recursive functions over algebraic datatypes; [Syntax-Guided Synthesis (SyGuS)](https://www.cis.upenn.edu/~alur/SyGuS13.pdf) defines synthesis as finding a grammar-bounded term satisfying a logical spec via CEGIS; [Program Sketching](https://doi.org/10.1145/3408991) adds live bidirectional evaluation so recursive functions need not have trace-complete example sets; [FlashFill / search-based PBE](https://cacm.acm.org/research/search-based-program-synthesis/) shows practical end-user transformation synthesis; [component-based table synthesis](https://fredfeng.github.io/papers/pldi17-extend.pdf) builds sketches from reusable components; [interactive synthesis](https://arxiv.org/html/1703.03539v1) refines incomplete intent; [SyGuS-Comp](https://arxiv.org/pdf/1611.07627v1.pdf) provides benchmarks; [provable vs probabilistic synthesis review](https://arxiv.org/abs/2508.00013) warns that example consistency is not full correctness; and [inductive-deductive verified synthesis](https://arxiv.org/html/2605.23109) combines AI generation with mechanized verification.

Adoption: `effect synthesize<Spec, Grammar, Examples>` declares a logical spec, a candidate grammar, and examples. `example-refine-elab` elaborates examples into refinement types (POPL-2016 style), with negative examples as disequalities; `sygu-grammar-check` validates the grammar against the effect/type context; `hole-constraint-solve` fills sketch holes via SMT/CEGIS under declared constraints; `type-example-verify` proves type soundness and example soundness of the synthesized term; `live-bidir-synth` applies bidirectional evaluation to recursive synthesis without trace-complete examples; `component-sketch-synth` composes law-checked library components (§22.4) into sketches; `interactive-intent-refine` turns agent/user feedback into additional refinements; `inductive-deductive-verify` admits an AI-proposed candidate only after the kernel proof succeeds; `synthesis-soundness-check` records the theorem connecting spec, examples, and synthesized code in the manifest. `hisynth` explores grammars, examples, and search budgets.

### 48.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `example-refine-elab` | `std::synth` examples | Elaborates each problem's examples into refinements of the function to synthesize |
| `sygu-grammar-check` | grammar + candidates | Rejects a candidate that uses an operation the problem's grammar does not produce |
| `hole-constraint-solve` | sketch with holes | Fills a sketch's integer holes from the examples and adds the function, with one kernel-proved theorem per example |
| `type-example-verify` | defined function | Checks that a function the module defines satisfies every example of its problem |
| `live-bidir-synth` | grammar + examples | Enumerates terms of the grammar bottom-up until one satisfies every example, and adds it with one kernel-proved theorem per example |
| `component-sketch-synth` | proved std::int components | Composes the proved library components into the function, with one kernel-proved theorem per example |
| `interactive-intent-refine` | feedback examples | Adds the problem's feedback examples as further refinements |
| `inductive-deductive-verify` | candidates | Reports which candidates satisfy every example and which fail, with a counterexample |
| `synthesis-soundness-check` | synthesized function | Records the kernel-proved example theorems tying the specification to the code |


## 49. Certified robustness under distribution shift

This pass extends NN robustness (§23.4) from pointwise perturbations to shifts of the input distribution itself, with sound certificates and type-level shift budgets.

### 49.1 Distributional robustness certificates

Research: [Certified Learning under Distribution Shift: Sound Verification and Identifiable Structure (2026)](https://arxiv.org/html/2602.17699) gives a shifted-risk certificate `sup_{Q:Shift(P,Q)≤ρ} R_Q(f) ≤ R_P(f) + ρ·Lip(ℓ∘f) + Stat(n,δ)` and connects it to sound ReLU verification via bound propagation/convex relaxation; [Certifying Model Accuracy under Distribution Shifts](https://arxiv.org/abs/2201.12440) uses input randomization in transformation spaces for bounded Wasserstein shifts; [Toward Certified Robustness Against Real-World Distribution Shifts](https://arxiv.org/abs/2206.03669) learns perturbation sets with generative models and uses abstraction refinement for sigmoid/tanh; [Dafny-verified robustness certifier](https://arxiv.org/abs/2505.06958) addresses unsound approximate certifiers; [Wasserstein adversarial robustness framework](https://arxiv.org/abs/2110.06816), [Hellinger-distance distributional robustness at ImageNet scale](https://proceedings.mlr.press/v162/weber22a/weber22a.pdf), [adversarially robust kernel smoothing](https://proceedings.mlr.press/v151/zhu22d.html), [tight Wasserstein certificates/attacks for GELU/SiLU Transformers](https://arxiv.org/abs/2510.10000), [global robustness verification](https://people.eecs.berkeley.edu/~daw/papers/verif-ccs21.pdf), and the [certified-robustness SoK](https://arxiv.org/abs/2009.04131).

Adoption: `effect robust<Metric, Radius, Bound>` extends `nn<Spec>` with a shift metric (Wasserstein, Hellinger, transformation group), radius `ρ`, and a risk/accuracy bound. `shift-metric-typecheck` validates metric declarations; `shift-risk-cert` proves the shifted-risk inequality with a statistical term over dataset size/confidence; `lipschitz-compose` composes Lipschitz bounds of layers/loss with the shift radius; `wasserstein-verify` and `hellinger-cert` discharge metric-specific certificates (including GELU/SiLU transformers); `generative-perturb-verify` handles learned perturbation sets with abstraction refinement; `global-robust-verify` proves global (not only example-wise) robustness where the model class supports it; `certifier-soundness-check` requires the certificate-producing routine itself to be verified (Dafny-style) before its output is trusted; `shift-grade-report` records metric/radius/bound/dataset hash in the manifest. `hishift` explores shift radii and accuracy/cost tradeoffs.

As implemented, claims are `std::nn` `ShiftBound` constants (metric, radius, empirical risk, samples, δ, loss Lipschitz constant, bound, observed samples or weights) and `GlobalRobustness`/`Perturbation` constants; the network's Lipschitz constant is the product of sound per-layer operator-norm bounds; `certifier-soundness-check` runs the program's own `std::nn::forward` at compile time on a grid of each region against the certifiers' model and bounds.

### 49.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `shift-metric-typecheck` | metric declaration | Validates shift metric and radius |
| `shift-risk-cert` | model + distribution | Proves shifted-risk bound with statistical term |
| `lipschitz-compose` | layer bounds | Composes Lipschitz constants with radius |
| `wasserstein-verify` | Wasserstein spec | Discharges optimal-transport certificate |
| `hellinger-cert` | Hellinger spec | Discharges Hellinger robustness certificate |
| `generative-perturb-verify` | learned perturbation set | Verifies with abstraction refinement |
| `global-robust-verify` | global property | Proves global robustness |
| `certifier-soundness-check` | certifier code | Verifies the certifier before trusting outputs |
| `shift-grade-report` | certificate | Records shift grades in manifest |


## 50. Verified distributed systems and fault-model transformers

This pass brings machine-checked distributed-system verification into the language's consensus and session effects (§17.3, §17.2), with explicit fault models and boundary assumptions.

### 50.1 Fault models, invariants, and refinement

Distributed verification research: [Verdi framework](https://homes.cs.washington.edu/~ztatlock/pubs/verdi-wilcox-pldi15.pdf) (Coq framework for implementing/verifying distributed systems; network faults: crash, reorder, drop, duplicate; verified system transformers transfer guarantees from idealized to realistic fault models without extra proof burden), [verified Raft with 90 invariants and state-machine safety ⇒ linearizable replication, extracted to OCaml](https://homes.cs.washington.edu/%7emernst/pubs/raft-proof-cpp2016.pdf), [Verdi Raft implementation](https://github.com/uwplse/verdi-raft), [IronFleet](https://www.microsoft.com/en-us/research/wp-content/uploads/2015/10/ironfleet.pdf) (TLA-style state-machine refinement + Hoare logic; Paxos-based replicated state machine and sharded KV; safety *and liveness*; competitive performance), [boundary-assumption bug study](https://homes.cs.washington.edu/~arvind/papers/dsbugs.pdf) (bugs concentrate where verified components meet unverified assumptions/interfaces), [Raft model checking](https://ksiresearch.org/seke/dmsviva23paper/paper010.pdf), and [EventML liveness/log compaction/serialization](https://jamesrwilcox.com/raft-proof.pdf) related work.

Adoption: `effect distributed<FaultModel, Guarantee>` declares the fault model (crash/reorder/drop/duplicate) and the target guarantee (StateMachineSafety, Linearizability, Liveness). `fault-model-typecheck` checks protocol code against the declared network model; `invariant-synth` proposes the inductive invariants (Verdi's 90-invariant style), each discharged by the kernel; `state-machine-safety` proves replicas never disagree on committed entries; `linearizability-proof` connects safety to linearizable replication (the Raft end-to-end theorem); `vst-transfer` applies Verdi-style verified system transformers to lift an idealized-model guarantee to a realistic fault model with no additional proof burden; `refinement-map-check` discharges IronFleet-style abstraction/refinement maps from implementation to spec; `liveness-proof` proves progress properties (e.g. leader election) under fairness assumptions; `boundary-assumption-check` audits every assumption at verified/unverified interfaces (the empirical bug source) and emits explicit obligation certificates; `distributed-extract` emits executable code from the proved model with the proof attached (PCC-style, §16.2). `hidistributed` explores fault models and invariants.

### 50.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `fault-model-typecheck` | protocol + fault model | Checks code against declared network faults |
| `invariant-synth` | protocol state | Synthesizes/proves inductive invariants |
| `state-machine-safety` | replicas | Proves agreement on committed entries |
| `linearizability-proof` | safety theorem | Derives end-to-end linearizability |
| `vst-transfer` | idealized proof + transformer | Lifts guarantee to realistic fault model |
| `refinement-map-check` | implementation + spec | Discharges TLA/Hoare refinement map |
| `liveness-proof` | protocol + fairness | Proves progress properties |
| `boundary-assumption-check` | interface assumptions | Certifies verified/unverified boundaries |
| `distributed-extract` | proved model | Extracts executable code with proof attached |


## 51. Verified parsers, formal grammars, and parser–printer round trips

This pass extends the verified binary parsers (§22.2) to text grammars and parser combinators, making grammar correctness intrinsic to the type.

### 51.1 Total and intrinsically verified parsers

Parser research: [Total Parser Combinators](https://www.cse.chalmers.se/~nad/publications/danielsson-parser-combinators.pdf) (termination guaranteed; dependent types distinguish finite from potentially infinite parser structure; supports forms of left recursion; machine-checked correctness) and its [bag-equality semantics of parser equivalence](https://www.cse.chalmers.se/~nad/publications/danielsson-parser-combinators/TotalParserCombinators.Semantics.html); [Dependent Lambek Calculus (PACMPL)](https://dl.acm.org/doi/full/10.1145/3729281) (linear types as grammars, linear terms as parsers; typing intrinsically gives soundness; weak/strong grammar equivalence, ambiguity/unambiguity, completeness via disjoint negative grammars); [Dependently Typed Grammars](https://www.andres-loeh.de/DependentlyTypedGrammars/DependentlyTypedGrammars.pdf) (grammar transformations preserving semantics); [Parsing Parses](https://jasongross.github.io/papers/2015-parsing-parse-trees.pdf) (Coq soundness/completeness with parse trees as structured evidence); [TRX verified parser interpreter](https://lmcs.episciences.org/686/pdf); [certified dependent regular grammars with Brzozowski derivatives](https://goto.ucsd.edu/~john/files/papers/depgrammars.pdf); [verified packrat PEG interpreter](https://dl.acm.org/doi/10.1145/3372885.3373836) (well-formed grammars terminate; parse traces as proof certificates; interpreters proven equivalent); [sound-and-complete CFG combinator parsing with an oracle](https://www.tom-ridge.com/www_resources/doc/ridge14sle_extended.pdf); [validated LR(1) parsers](https://xavierleroy.org/publi/validated-parser.pdf) (automaton agrees with CFG); and [parser/printer bidefinition verification in Isabelle](https://essay.utwente.nl/fileshare/file/104408/sleurink_MA_EEMCS.pdf).

Adoption: `effect parse_text<Grammar>` declares a typed grammar. `grammar-typecheck` checks well-formedness (Lambek-D-style); `parse-total-check` guarantees termination, including allowed left recursion (total combinators); `intrinsic-parser-verify` makes soundness/completeness intrinsic by typing rather than post-hoc; `grammar-equiv-check` proves weak/strong grammar equivalence for transformations (§22.4 laws); `parser-sound-complete` discharges parse-tree soundness/completeness with trees as evidence; `parse-trace-cert` emits PEG parse traces as reusable certificates; `lr1-validate` validates generated LR(1) automata against the grammar for high-assurance frontends; `printer-roundtrip-verify` proves parser/printer bidefinition round trips; `derivative-parser-lower` lowers regular grammars to proved Brzozowski-derivative matchers. `hiparse` explores grammars and parse strategies.

### 51.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `grammar-typecheck` | grammar | Checks well-formedness intrinsically |
| `parse-total-check` | parser combinators | Guarantees termination with left recursion |
| `intrinsic-parser-verify` | typed parser | Intrinsic soundness/completeness by typing |
| `grammar-equiv-check` | two grammars | Proves weak/strong equivalence |
| `parser-sound-complete` | parser + grammar | Discharges parse-tree evidence obligations |
| `parse-trace-cert` | PEG parse | Emits trace certificate |
| `lr1-validate` | LR(1) automaton + CFG | Validates agreement |
| `printer-roundtrip-verify` | parser + printer | Proves round-trip bidefinition |
| `derivative-parser-lower` | regular grammar | Lowers to proved derivative matcher |


## 52. Verified high-level synthesis to RTL

This pass extends the `hw`/CGRA targets (§17.4, §40) with a formally verified path from HILANG code to synthesizable RTL.

### 52.1 Correct-by-construction HLS

HLS/formal-hardware research: [Vericert: formally verified high-level synthesis (PACMPL 2022)](https://dl.acm.org/doi/10.1145/3485494) (extends CompCert with a hardware-oriented IR and Verilog backend, proven correct in Coq), [HLS tools should be proven correct](https://yannherklotz.com/papers/latte21_hlsspc.pdf), [hyperblock scheduling for verified HLS (PLDI 2024)](https://yannherklotz.com/papers/pldi24_hsvhls.pdf) (Coq-verified SAT-backed validator), [resource sharing in Vericert-Fun](https://yannherklotz.com/papers/fccm22_rsvhls.pdf), [certified Fe-Si Bluespec-like HDL synthesis](https://arxiv.org/pdf/1301.4779), [Device Calculus: typed λ-calculus for Mealy machines with mechanized FIRRTL subset semantics in Agda](https://dl.acm.org/doi/fullHtml/10.1145/3479394.3479417), [ReWire functional HDL with effects/monads and a security type system in Coq](https://harrisonwl.github.io/assets/papers/tecs18.pdf), [predictable accelerators with time-sensitive affine types (Dahlia)](https://doi.org/10.1145/3385412.3385974), [CλaSH type-directed synthesis](https://research.utwente.nl/en/publications/digital-circuit-in-c%CE%BBash-functional-specifications-and-type-direc/), [FHW Haskell→SystemVerilog](https://cs.columbia.edu/~sedwards/papers/edwards2019fhw.pdf), and [pure functional languages in CIRCT RTL compilers](https://capra.cs.cornell.edu/latte26/paper/latte26-final14.pdf).

Adoption: `effect hls<Timing, Area>` declares timing and area budgets. `time-affine-typecheck` applies Dahlia-style time-sensitive affine types so scheduling/resource use is predictable; `hls-schedule-verify` proves the generated schedule (hyperblocks) against the source semantics; `sat-validate-hls` uses the SAT-validated Coq-style validator for scheduling correctness; `resource-share-verify` proves resource sharing preserves functional behavior; `device-calc-lower` lowers to a typed Device-Calculus/FIRRTL-like Mealy-machine IR; `rewire-effect-verify` checks functional-HDL effects with the ReWire security type system; `fsm-extract` extracts synthesizable FSMs from Booth/Bluespec-style guarded rules; `rtl-emit` emits Verilog/SystemVerilog/FIRRTL with a mechanical correctness theorem; `hls-correctness-cert` attaches the end-to-end source→RTL proof to the manifest (companion to PCC/TAL, §16.2). `hihls` explores timing/area/resource-sharing tradeoffs.

### 52.2 New passes, tool, and audit update

| Pass | Consumes | Transformation |
|---|---|---|
| `time-affine-typecheck` | HLS effect + code | Predictable timing/resource types |
| `hls-schedule-verify` | schedule + source | Proves schedule semantics preservation |
| `sat-validate-hls` | schedule | SAT-backed validator certificate |
| `resource-share-verify` | shared resources | Proves behavior preserved by sharing |
| `device-calc-lower` | typed IR | Lowers to Mealy-machine/FIRRTL-like IR |
| `rewire-effect-verify` | functional HDL effects | Security/effect type check for hardware |
| `fsm-extract` | guarded rules | Extracts synthesizable FSMs |
| `rtl-emit` | verified IR | Emits Verilog/SystemVerilog/FIRRTL |
| `hls-correctness-cert` | proof chain | Attaches source→RTL correctness certificate |

A design is an `@[hls(T, A, units)]` total function over Int: T is the latency budget in cycles, A the area budget in functional units and `units` a global `std::hw.Units` value. `time-affine-typecheck` rejects an operation without a fixed-latency unit (division, comparisons, conditionals, calls) at its span; `hls-schedule-verify` and `sat-validate-hls` reject a budget T no schedule meets (the latter with the unsatisfiable SAT encoding); `resource-share-verify` rejects a budget A the shared datapath exceeds; `rewire-effect-verify` rejects a flow from an input labelled `@[secret(x)]` into a public result at the operation where it enters; `device-calc-lower` writes the Mealy machine (`--emit mealy`) and `rtl-emit` the Verilog (`--emit verilog`), both simulated against the function; `fsm-extract` adds `f_encoded`, the binary-encoded transition function of an `@[fsm]` function over enumerations; `hls-correctness-cert` records the chain in `domain_reports`.

---

**End of document.**
