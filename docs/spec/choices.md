# HILANG implementation choices

`docs/spec/specification.md` §0.1 and §11 require every implementation-defined
choice to be recorded here. The guiding rule for every open choice is the
one the project owner set: **pick the option that yields the most optimal
machine code**, subject to the axioms (A3 no undefined behaviour, A13 no
GC/RC, A14 one exact machine, A15 the binary over the compiler).

## C1. Integer semantics (A3, §6 `hi_trap`)

| Choice | Decision |
|---|---|
| `Int` | 64-bit two's complement. `+ - *`, unary `-` and `pow` are **checked**: a result outside `[-2^63, 2^63)` traps with exit code 74. |
| Wrapping arithmetic | `+% -% *%` are the modular (Z/2^64) operators; they never trap. |
| Check elimination | A checked operation whose result is proved in range (refinement facts, path conditions, backend range analysis) is compiled as the wrapping instruction: no check, no branch. The CORE mid-end rewrites proved checked operators to their wrapping form; the backend removes the checks its own range analysis proves. |
| Division | `/` and `%` truncate toward zero; a zero divisor traps with exit code 76 and `MIN / -1` traps with exit code 74 unless proved impossible. |
| Refinement logic | Formulas are interpreted over ℤ. This is sound because checked arithmetic either returns the exact integer result or traps, so a returning computation's value is the mathematical one. Wrapping operators are modelled exactly in linear integer arithmetic: `a +% b = a + b − 2^64·k` with a fresh `k ∈ {−1, 0, 1}`, and every `Int` variable is constrained to `[−2^63, 2^63)`. |
| `Nat` | `{v : Int \| v ≥ 0}`. `a - b` on `Nat` operands has type `Nat` when `a ≥ b` is proved under the path condition, and `Int` otherwise. |

Rationale: wrapping-only semantics would make the refinement logic either
unsound (ℤ) or nearly useless (Z/2^64: `x ≥ 1 ⊢ x + 1 ≥ 2` is false). Checks
cost one fused `jo`/flag branch only where nothing proves the range, and the
proof-driven mid-end removes them where the facts allow. Programs that want
modular arithmetic (hashes, checksums, cryptography) say so with `+%`.

## C2. Trap exit codes (`hi_trap`)

| Code | Trap |
|---|---|
| 70 | array, string or matrix index out of bounds |
| 71 | arena exhausted |
| 72 | send on a full channel |
| 73 | receive from an empty channel (deadlock) |
| 74 | integer overflow |
| 75 | stack overflow (guard page; signal handler on an alternate stack exits) |
| 76 | division by zero |
| 64 | a command-line argument the entry's Int/Nat parameter does not admit (C12) |
| 77 | a failed write or read of a standard stream (C12) |
| 79 | a read through a stale generational reference (std::genref `genGet`: the slot was freed since the reference was taken) |
| 78 | a freestanding exception or interrupt through a vector without a handler (C15) |

## C3. Surface syntax reconciliation (§1.2/§1.4 vs §12.1)

The worked example of §12.1 is normative over the EBNF where they disagree;
the EBNF is amended to match:

- `data D (x : T)… : Ty where` — parameters are a binder telescope, the
  optional result type gives the indices (inductive families, as in Lean and
  Idris). Indices of multiplicity 0 are erased: they cost no bytes and no
  instructions. `<…>` type-parameter lists are removed.
- `match e with` followed by layout-delimited arms `| p => e`.
- Blocks: newline-separated statements in a layout block; `let x ← e`
  binds the result of an effectful computation; `pure e` is a value
  injected into a computation.
- Type arguments are terms (`Vect (n + 1) a`); a multiplicity prefix is
  written only on binders (`(1 x : T)`, `(ω k : Int)`) and on a whole
  binder or arrow-domain type (`(xs : 1 Vect n Int)`, `a -> 1 Vect n a -> …`);
  in argument position `0` and `1` are index terms. `+` between two index
  terms is addition, between two types the sum type; the elaborator decides
  by the operands' sorts.
- The `[…]` index-parameter list of `data` is removed with `<…>`: indices are
  given by the result type of the telescope (`data Vect : Nat -> Type -> Type
  where` or `data Vect (n : Nat) (a : Type) where`). `[x : T]` remains only as
  the instance binder of functions. `<…>` remains only for the built-in type
  constructors (`Array<T, n>`, `Stream<…>`, `cap<…>`, …) and effect labels
  (`exn<String>`).
- One handler form: `handle h with e`. The `with h | e` and `with h handle e`
  forms are removed (`with` now only follows `match e` and `handle h`), as is
  the Core-style `case e of { … }`; `match` is the one case form.
- Inside a match arm `|` begins the next arm; it stays the bitwise-or
  operator elsewhere and inside brackets. Arms on their own lines align on
  the first arm's `|`, so a nested match cannot take the outer arms.
- A module body may start at the column of its `module … where` header, as
  in §12.1.
- Phase-2 declarations are chosen so that every use resolves at compile
  time and costs nothing at run time:
  - `structure S (params) where field : T …` declares an unboxed record
    (fields in declaration order). Values are built with `{ x := 1, y := 2 }`
    or the constructor `S.mk 1 2`; fields are read with `e.x` or by position
    with `e.1` (1-based). Field access binds tighter than application:
    `f p.x` is `f (p.x)`, `(f p).x` needs the parentheses, and `S.mk 1 2`
    applies `S.mk`.
  - `class C (a : Type) extends D a, … where method : T …` and
    `instance name? binders? : C T where method args = e …` are resolved by
    instance search during elaboration and specialised at each use, so no
    dictionary is passed at run time; `[inst : C a]` binders name an
    instance requirement. Method arguments are atomic patterns. A class
    body may define a default method the same way (`method args = e`); an
    anonymous instance is named `inst` + the class + the heads of its type
    arguments (`instOrdInt`, `instShowList`).
  - `mutual … end` groups declarations that refer to each other; `end`
    stands at the column of `mutual`.
  - `structure`, `class`, `mutual` and `end` are keywords only where a
    declaration starts, so existing operations named `class` or `end` stay
    valid.

## C4. Solvers and libraries (§9.2, §8.2)

- The in-process decision procedures (exact Fourier–Motzkin with Farkas
  certificates over ℚ, the Omega test for integer completeness, BDDs for
  bit-vectors) are the trusted, certificate-producing path; their
  certificates are replayed by the kernel.
- Z3 and cvc5 are run as external processes over SMT-LIB2 when installed.
  With `--solver=both` both run; any disagreement with each other or with the
  in-process decision is a hard error. A `sat` answer for an obligation is a
  hard error carrying the model.
- No cgo: the compiler remains a static, reproducible Go binary.

## C5. Default effect row for `=>`

`{io, state<World> | ρ}` (§11 recommended default).

## C6. Region growth

Bump allocation in an arena reserved once with `mmap` (lazy pages), halving
the reservation until it succeeds; exhaustion traps with 71.

## C7. Canonical encodings

Canonical CBOR (RFC 8949 §4.2.1 deterministic encoding) for every hashed
artifact; BLAKE2b-256 content addresses.

**BLAKE2b-256 on the REAPI wire.** REAPI v2 enumerates its digest
functions (SHA-256, SHA-1, MD5, VSO, SHA-384, SHA-512, MURMUR3,
SHA256TREE, BLAKE3) and has no BLAKE2b. Proto3 enums are open, so HILANG
carries BLAKE2b-256 as the private `DigestFunction` value `0x4859`
("HY") in every `digest_function` field. Its servers advertise exactly
that value in `CacheCapabilities.digest_functions` and
`ExecutionCapabilities.digest_functions`. In ByteStream resource names it
is `hilangblake2b256`, in the `.../blobs/{digest_function}/{hash}/{size}`
form REAPI v2.3 uses for every non-SHA-256 function. Digests are 64 hex
digits with the blob size. `hibuild` checks a remote's Capabilities
before use. A server that does not know the value rejects the requests
rather than misreading the digests. The bazel-remote HTTP protocol
(`/ac/`, `/cas/`) has no digest-function field; its paths carry the
BLAKE2b hex digests.

No SHA-256 mode for third-party servers (bazel-remote, Buildbarn): it
would give every artifact a second, wire-only address that the action
keys, manifests and lockfiles (all BLAKE2b) cannot name. Every blob
would then need a translation table, and cache hits would depend on it.
The private enum value is the only extension point REAPI offers.
Endpoints are `hibuild serve` instances or servers configured for it.

## C8. Quantifiers in the refinement logic

A quantifier is decided by instantiation over a finite set of naturals:
`∀ i < N, φ` / `∀ i ≤ N, φ` / `∀ i : Fin N, φ` (and `∃`) with `N` a
literal, at most 64 instances per quantified formula, become the
conjunction (disjunction) of the instances. A symbolic or missing upper
bound, a lower bound only, membership (`∈`) or any other domain is
rejected at the quantifier as outside the decidable fragment. Rationale:
the instances stay in the linear-arithmetic fragment the in-process
procedures decide and certify (C4); a symbolic bound would need
quantifier instantiation heuristics whose failures are not decisions.

## C9. Instance resolution and dictionaries

Instance arguments are resolved during elaboration, never at run time.
Search is deterministic and depth-bounded (16): the locals of a class type
(innermost first) and their superclass projections, then the instance
table in declaration order, recursively for the instance's own instance
binders. Two instances whose heads unify overlap and the later one is a
declaration-time error (coherence: every goal has at most one global
solution, so the order never changes the meaning). Monomorphization
specializes each function on its instance arguments and turns a method
call of a known instance into a direct call of that instance's method; an
instance survives only where a class-typed value is used at run time.
Rationale: a direct call can be inlined and specialized further, a
dictionary load cannot.

## C8. Effect handlers

| Choice | Decision |
|---|---|
| Lowering | Generalized evidence passing (Xie and Leijen, ICFP 2021) as a CORE→CORE translation (`core.LowerEffects`) after defunctionalization. No stack copying, no runtime handler search: the same code shape on every target, Wasm included. |
| Handler resolution | Static. Every function is specialized to the handler of each operation it performs and to the closures its parameters may hold; a perform names its clause at compile time. An operation the entry performs that no handler handles is an error (`E.UNHANDLED`). |
| Tail-resumptive clauses | A clause whose every path ends in `resume k e` and that performs no handled operation runs in place, inlined at the perform: no continuation, no check. |
| Handler state | Parameterised handlers: `handler h (s : S) : E where …`, `handle h e₀ with …`, and `resume k v with e₁, …, eₙ` to re-install the handler with new parameters (Plotkin and Pretnar's parameterised handlers). The parameters live in one arena cell per activation; omitted, they are the clause's. |
| Other clauses | Yield bubbling through a yield cell, selectively (only where a yielding clause is in the evidence); continuations are defunctionalized join functions composed at bind points, so multishot resumption needs no copying. A continuation capturing a linear value is rejected under a multishot handler. |
| Operation names | An operation is identified by its effect: rows, performs and clauses carry labels `E.op`, and `E<T…>.op` for an instance of a parameterised effect (row equality is ACUI on these labels, so two instances are distinct). `perform E.op(…)` names it; a bare `op` is the operation of the one effect declaring it, and two candidates are an ambiguity error listing both. |
| Parameterised effects | `effect E (A : Type) … { op : … A … }`: operation types may mention the parameters. A perform's instance is inferred from its arguments and its expected type and recorded on the term (its binders) and in its label; a handler declares the instance it handles (`handler h : E T`, recorded in its fields). `throw e` is always the built-in exception. |
| Admission | `Check` re-checks every handler clause from the payload: operation and instance, argument patterns, body typing with `k : Π(B, P₁…Pₙ) → A` (operation result, handler parameters, answer), and at most one resume per path unless the handler is multishot. The answer type A is that of the clauses not ending in resume; `handle`'s body must agree with it. During elaboration the first such clause fixes A for the clauses after it, so a later clause may pass `resume k v` to a function over A (`mix w t (resume k true) (resume k false)`). |

## C10. The standard library and the prelude

The library is HILANG source embedded in the compiler (`std/`); `std::…`
imports never consult the module path. `std::prelude` is opened in every
module outside the library unless the module carries `@[no_prelude]`.
Opened names rank below the module's own declarations and the builtins,
and a name two opened modules define stays qualified-only. The prelude is
linked lazily: only the declarations a module reaches are kept, so an
unused prelude changes neither the CORE nor the binary. Rationale: the
library costs nothing unless used, and every kept declaration is
re-certified in the importing module's manifest.

## C11. Register files and the handler-environment register

No register is reserved for a handler environment (§5.2 formerly reserved
R10/X16/t6/r6): handlers are resolved at compile time, so the register
would carry nothing and cost one allocatable register in every function.
The registers the encoders need between instructions are their scratch set
(x86-64 R10/R11; AArch64 X8, X16, X17 — X16/X17 are the ABI's IP0/IP1;
RISC-V t0–t2; eBPF r4/r5); every other general and FP register is
allocatable, and functions save only the callee-saved registers they
write. Binary64 values that only floating-point operations define and use
live in FP registers. LIR signatures carry a class (Int or Float) per
parameter and result, and Float parameters and results travel in §5.1's FP
argument registers (x86-64 XMM0–7, AArch64 v0–v7, RISC-V fa0–fa7, numbered
independently of the integer ones; the rest go to the stack in parameter
order), so a binary64 crossing a call never visits an integer register.

## C12. Proof automation over inductive data

The proof kernel stays a replayer of text-level rewrite steps over
uninterpreted application atoms (no congruence closure): every `simp` step
(a hypothesis or law rewrite, the unfolding of a named application, a
hypothesis reverted into the goal, a contextual simplification) is
recorded and re-run by the kernel with the same deterministic procedure.
Equality inside atoms is handled by substitution: after unfolding, the
cases are simplified under their guards, and an equation `f(…) = t` in a
case's context replaces `f(…)` there. Unfolding is bounded by smart
unfolding (a recursive definition whose case the arguments do not decide
stays folded unless an argument is a constructor) instead of a fuel
counter, and an unfolding step names the application it unfolds so a
renamed imported proof replays. Rationale: proofs stay small certificates
any module can re-check, and the procedures needed for the library's
laws (lists, sorting, persistent maps, run-length coding, LTL monitors)
are all decidable steps the kernel can repeat. Laws over data (`@[law]`
whose parameters are not all Int) are applied by the CORE mid-end
(`proof-rewrite`) rather than the backend's integer e-graph; their sides
are CORE terms the kernel ties to the proved statement, calling only total
pure functions, so a rewrite never changes effects or termination.

## C12. Program entry and standard I/O

| Choice | Decision |
|---|---|
| Entry | `main` (any parameters) is the entry. It takes nothing, Int/Nat parameters, or one `Array String` or `List String`. `Array String` is the documented form: one arena block of argc−1 words (no constructor tags, O(1) indexing), the cheapest code. Other parameter types are rejected (`E.ENTRY`): a refinement or another type would be assumed, never checked. |
| Int/Nat arguments | Parameter i is argument i+1 in decimal: an optional `-`, then at least one digit. A missing argument reads 0. Other text, or a negative Nat, exits 64 (EX_USAGE). A value outside Int exits 74. The parse is inline IR over the argument block (`OpArgv`, the initial stack pointer natively), with no allocation. This is the cheapest correct form for numbers, so `main (n : Int)` stays. |
| `Array String` / `List String` | The arguments after the program name. Each is copied once from the initial stack into the arena. Zero-copy views are impossible: strings carry their length in the word before their first byte, and the kernel packs argv strings back to back. |
| Result | `Unit` exits 0. `Result e a` exits with Ok's value when a is Int/Nat, otherwise 0. Err writes a String error and a newline to stderr and exits 1, exits with an Int/Nat error's value, or exits 1 for other error types. Any other result's word is the exit status. |
| Io | `std::io`'s `@[native] effect Io { write; writeInt; read; readAll; poll }`. An operation no handler handles is performed by the default handler at the entry: direct system calls (Linux write/read; WASI fd_write/fd_read, wasm64 through its window). A user handler of Io replaces it. `print println eprint eprintln readStdin readAllStdin` are the library functions; the four writers take any value of the class `Display a` (instances String, Int, Nat, Bool and `List a` of a Display type) and are specialised to its instance during monomorphization (C9), so `println 42` calls the Int instance directly: no dictionary, no indirect call. The prelude opens std::io (unused declarations are dropped, so this costs nothing). A module's own effect named `Io` shadows it. |
| Buffering | stdout uses one static 64 KiB `.bss` buffer (after the constants on Wasm), written with one system call when full and at every program exit (entry exit, uncaught throw, Err result), before any stderr message. A write that cannot fit next to the pending bytes, and is at least the buffer's size, goes out directly. Reading fd 0 writes the pending output first, so prompts appear. A trap's cold exit writes it too, at no cost on the paths that do not trap; the stack-overflow signal handler (75) does not. Program exits never abort or unwind. stderr and other descriptors are unbuffered. Separately compiled objects share no buffer and write fd 1 directly. `print_string`/`print_int` use the same path. A failed write or read exits 77 (EX_IOERR). `readAll` grows one arena string in place by 64 KiB steps. |

## C13. Element-typed arrays

`Array T` holds one machine word per element: Int, Nat and Bool values
directly, a Float as its IEEE-754 bits (the register allocator loads and
stores it straight from FP registers where it is used as a float), a
String or data value as its pointer. Elements are never stored inline as
multi-word records. The builtins take the element type as an erased
implicit argument (`array_new : {T} → Int → T → Array T ! {alloc}`,
`array_len`, `array_get`, `array_set`); monomorphization erases it, so the
code is the same word code for every T and costs nothing. `array_new n x`
fills with x: no element is ever an uninitialised word (A3). Arrays are passed
at multiplicity 1 to the builtins and updated in place at their last use.
Reading a linear array (`array_get a i`, `array_len a`) borrows it for the
read only (a two-phase borrow, as in Rust): the read must come before the
array is consumed, outside any closure, and returns a word that cannot
hold the array. A call consumes a linear argument after all its arguments
are evaluated, so `array_set a i (array_get a j + 1)` and stencils
type-check; a read after the consuming use, or from a closure, is
rejected. A read the array outlives is not released by lifetime-place.

## C14. Float to text

`Display Float` (std::float) writes the shortest decimal that reads back
as the same binary64, in the format of Go's `strconv.FormatFloat(x, 'g',
-1, 64)`: positional for decimal exponents −4 ≤ E < 6, otherwise
`d.ddde±XX`; `0`, `-0`, `+Inf`, `-Inf`, `NaN`. The digits come from
Giulietti's Schubfach (the OpenJDK form). Rationale: it has a correctness
proof, needs one table of 617 128-bit powers of ten (9.9 KB; Ryu's two
tables are 668 entries, Dragonbox's full cache is the same size), and all
of its arithmetic is on non-negative 63-bit words, so it needs only the
signed high product `mulhi` (one instruction on each ISA) and no unsigned
comparison, which `Int` lacks. Dragonbox and Żmij are faster in C++ (Żmij
about 1.7× Dragonbox), but they need unsigned 128-bit arithmetic, and
Żmij's candidate pruning has no published proof. The table is two
617-arm `match`es, which the backend lowers to constant word tables (a
dense Int-literal match whose arms are all constants is a range test and
one load). Subnormals below Schubfach's C_tiny (5e-324, 1e-323) are
written directly. `mulhi`/`umulhi` lower to imul/mul, smulh/umulh and
mulh/mulhu, and to four 32-bit products on Wasm and eBPF.

## C15. Freestanding interrupts and SBI

| Choice | Decision |
|---|---|
| Declaration | `handler h (caps…) : interrupt<n> where op fire => body` handles vector n for the whole program. Returning from the clause returns from the interrupt, so there is no continuation. Parameters may only be capabilities: the platform grants them, as it does the entry's. The body may perform only `sbi`. Interrupts are enabled after the stack is set up, just before the entry is called. Allocation, standard I/O (the interrupted code's arena and buffers), exceptions and other effects are rejected. |
| Vectors | x86-64 IDT 0–255; AArch64 table entry 0–15 (2 KiB aligned, 16 × 128 B, in `.text.vectors`); RISC-V vectored stvec: 0 = every exception, n = interrupt cause n. A vector without a handler halts with 78. |
| Stubs | They save every caller-saved general and FP register, plus ELR/SPSR or sepc/sstatus, call the handler with the platform ABI, restore, and return with iretq/eret/sret. Startup sets VBAR_EL1 (and CPACR_EL1.FPEN), builds the IDT and runs lidt, sets stvec (and sstatus.FS), and enables the declared interrupts. Freestanding x86-64 code uses no red zone. |
| SBI | `sbi_call`/`sbi_value eid fid a b c` are accepted only in a function holding a `cap<SBI>` parameter, and exist only on riscv64-unknown-none-elf. No code can construct a capability, so the authority comes from a capability parameter of the entry or of a handler and is passed on explicitly. Capabilities have no runtime value: native code generation always erases capability parameters and the arguments that pass them (`core.EraseCapabilities`). std::sbi wraps the calls: consolePutchar/consoleWrite (DBCN), setTimer (TIME; startup disarms the timer when a timer handler exists), systemReset/shutdown (SRST), waitForInterrupt (HSM retentive suspend), specVersion, probeExtension. |

## C16. Higher-rank polymorphism

| Choice | Decision |
|---|---|
| Syntax | `∀ a (n : Nat). T` is the Π over implicit, erased binders (of type `Type` unless annotated); its scope extends as far right as possible, so a rank-2 parameter is written `(f : ∀ a. a -> a)`. `f @T` passes an explicit type argument to the next implicit binder (`@` directly followed by a type atom; `@[` stays an attribute). A lambda may bind its type variable, `fn {a : Type} (x : a) => x`. |
| Elaboration | Dunfield–Krishnaswami bidirectional rules in the core elaborator: checking against `∀ a. T` makes `a` a rigid variable and abstracts the term over it (∀I), a polymorphic name checked against a less polymorphic type is instantiated with metavariables (∀L), and synthesis keeps a local's polymorphic type. A monomorphic argument for a rank-2 parameter is rejected (`Int` is not the rigid `a`). |
| Run time | None. A parameter of polymorphic function type is a specialization parameter, like an instance argument (C9): the function is copied per polymorphic argument (`apply ident` calls `apply%ident`, a lambda gets a digest name) and the type applications inside the copy reduce to direct calls of the argument's own instances (`ident%Int`). There is no uniform boxed representation and no polymorphic closure, so every call stays direct and specializable. |
| Restriction | A polymorphic argument must not capture a run-time local (`E.ELABORATE`: pass the value as an argument instead): it is substituted into the callee at compile time. Type variables and the caller's own rank-n parameters may occur. |
