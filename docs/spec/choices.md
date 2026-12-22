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
| 64 | a command-line argument the entry's Int/Nat parameter does not admit (C18) |
| 70 | array, string or matrix index out of bounds |
| 71 | arena exhausted |
| 72 | send on a full channel |
| 73 | receive from an empty channel (deadlock) |
| 74 | integer overflow |
| 75 | stack overflow (guard page; signal handler on an alternate stack exits) |
| 76 | division by zero |
| 77 | a failed write or read of a standard stream (C18) |
| 78 | a freestanding exception or interrupt through a vector without a handler (C15) |
| 79 | a read through a stale generational reference (std::genref `genGet`: the slot was freed since the reference was taken) |
| 80 | a foreign function declared to return a Nat returned a negative value (C21) |
| 81 | linked C code's stack protector found its canary overwritten (`__stack_chk_fail`, C21; "*** stack smashing detected ***" on standard error) |

Arena exhaustion (71) is not an obligation of an allocation the program
cannot observe. Allocation addresses are unspecified (any fresh block), so
an allocation whose block no value, call, store or result reaches — a pair
built and taken apart in one function, a constructor matched on its known
tag — may be elided with its stores, its fields kept in registers (scalar
replacement); a program that would have exhausted the arena only through
such allocations then runs on. An allocation the program can reach stays,
and with it its trap. The `allocation ≤ g` grade counts every constructor,
so it remains an upper bound on what the compiled program allocates.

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
- Pure Rust, zero solver FFI bindings: the compiler builds via Cargo (Rust 2024 edition, 23-crate workspace) into the unified multicall `hilang` binary (`crates/hi-cli`), invoking external Z3/cvc5 subprocesses via `crates/hi-solver/src/process.rs`.

## C5. Default effect row for `=>`

`{io, state<World> | ρ}` (§11 recommended default).

## C6. Region growth

Bump allocation in an arena reserved once with `mmap` (lazy pages), halving
the reservation until it succeeds; exhaustion traps with 71.

A freestanding image has no operating system to reserve from: its arena is
a fixed region of `.bss` the program sizes. `hic --arena=<bytes>[K|M|G]`
gives the size; without it, the entry's proved constant allocation bound
(`allocation ≤ g` with g independent of the parameters, or `no_alloc`,
checked by the resource analysis) rounded up to 4 KiB (one page at
least); without one, 64 MiB, which with the image and its 1 MiB stack fits
the 128 MiB of RAM a QEMU machine has by default. The program's object
carries the size (the absolute symbol `__hi_arena_bytes`) to the startup
object, so separately linked programs keep it. Exhaustion traps with 71,
as natively.

## C7. Canonical encodings

Canonical CBOR (RFC 8949 §4.2.1 deterministic encoding) for every hashed
artifact; BLAKE2b-256 content addresses.

**SHA-256 on the REAPI wire.** HILANG's identities — action keys, the
local CAS, package tree digests, manifests and lockfiles — are BLAKE2b-256.
REAPI v2 enumerates its digest functions (SHA-256, SHA-1, MD5, VSO,
SHA-384, SHA-512, MURMUR3, SHA256TREE, BLAKE3) and has no BLAKE2b, so the
remote layer speaks SHA-256, the default every REAPI server and the
bazel-remote HTTP protocol accept: `digest_function` is `SHA256`, servers
must list it in `CacheCapabilities.digest_functions`, ByteStream resource
names take REAPI's SHA-256 form without a digest-function component
(`{instance}/blobs/{hash}/{size}`, `{instance}/uploads/{uuid}/blobs/{hash}/{size}`),
and the HTTP protocol's `/cas/` paths carry SHA-256 hex. No translation
table exists: a cached action is the REAPI `Action` whose input root
holds only the action's canonical key material, so its digest is a
function of the BLAKE2b key alone; its result carries, besides the
outputs, an auxiliary record of each output's BLAKE2b digest (and the
solvers used), so a hit names its outputs in local terms before anything
is downloaded. Every blob received is checked against its SHA-256 address
and, for outputs, against the recorded BLAKE2b digest, so a remote can
neither substitute bytes nor mislabel them. `hibuild serve` stores blobs
by SHA-256. Endpoints are any REAPI v2 server.

## C8. Quantifiers in the refinement logic

A quantifier binds an integer over a range whose ends are any terms:
`∀ i < n, φ` / `∀ i ≤ n, φ` range over the naturals below or up to `n`,
`∀ i > n, φ` / `∀ i ≥ n, φ` over the naturals above it (the binder
predicate guards the body), `∀ x : Fin n, φ` over `[0, n − 1]`,
`∀ x : Nat, φ` over the naturals, `∀ x : Int, φ` and `∀ x, φ` over the
64-bit integers; `∃` alike. Membership (`∈`) and other domains are
rejected at the quantifier. A quantifier stays one formula of the logic
(`(∀ %0 ∈ [0, -1 + n], φ)` canonically, its variable named by depth); a
proof eliminates it in the refutation of `H ∧ ¬goal`, by steps its
certificate records and the kernel replays: an existential (an `∃`
hypothesis, a `∀` goal) holds at a fresh witness constant, or expands to
the disjunction of its instances over a literal range of at most 64
values; a universal is replaced by its instances at the terms the
certificate lists. The prover finds the terms by E-matching (the body's
applications that mention the variable, matched against the problem's
ground applications, three rounds), takes every value of a literal range
of at most 64, and adds functional-congruence instances
(`s ≠ t ∨ f(s) = f(t)`); the `cegis` tactic adds counterexample-guided
instances (the terms a model of the instances so far violates) and
reports the model that survives. Rationale: instantiation at any term is
sound, so search heuristics never enter the trusted kernel, which only
re-derives each instance; a symbolic bound such as `len(a)` is the common
case for array contracts, and literal expansion at elaboration would
neither scale nor cover it.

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

No register is reserved for a handler environment (specification §5.2):
handlers are resolved at compile time, so the register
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

## C17. Effect handlers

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

## C18. Program entry and standard I/O

| Choice | Decision |
|---|---|
| Entry | `main` (any parameters) is the entry; without one, the first function of one parameter the entry ABI admits, else the first admitted one of none. It takes nothing, Int/Nat parameters (refined or not), or one `Array String` or `List String`. `Array String` is the documented form: one arena block of argc−1 words (no constructor tags, O(1) indexing), the cheapest code. Other parameter types are rejected (`E.ENTRY`): they would be assumed, never checked. |
| Int/Nat arguments | Parameter i is argument i+1 in decimal: an optional `-`, then at least one digit. A missing argument reads 0. Other text, a negative Nat, or a value a parameter's refinement does not admit exits 64 (EX_USAGE). A value outside Int exits 74. The parse is inline IR over the argument block (`OpArgv`, the initial stack pointer natively), with no allocation. Refinements are checked after every argument is parsed (so one may name any Int/Nat parameter): each comparison Σ cᵢ·xᵢ + k ⋈ 0 is evaluated exactly in 128-bit two's complement (one multiply and multiply-high per term). A refinement must be quantifier-free, linear over the entry's Int/Nat parameters, and satisfy Σ\|cᵢ\|·2⁶³ + \|k\| < 2¹²⁷; any other is rejected (`E.ENTRY`). This is the cheapest correct form for numbers, so `main (n : Int)` stays. |
| `Array String` / `List String` | The arguments after the program name. Each is copied once from the initial stack into the arena. Zero-copy views are impossible: strings carry their length in the word before their first byte, and the kernel packs argv strings back to back. |
| Result | `Unit` exits 0. `Result e a` exits with Ok's value when a is Int/Nat, otherwise 0. Err writes a String error and a newline to stderr and exits 1, exits with an Int/Nat error's value, or exits 1 for other error types. A result whose word holds no address (Int, Nat, Bool, Char, Float's bits, an enumeration's tag, a packed word, an unboxed or sentinel constructor of such a field) is the exit status. Every other result (strings, arrays, boxed data, closures) exits 0: its word is an address, which differs between targets and runs. |
| Io | `std::io`'s `@[native] effect Io { write; writeInt; writeChar; read; readAll; poll; open; close; put; stat; unlink; rename; mkdir; readDir; args; environ; clock; sleep; exit }`. An operation no handler handles is performed by the default handler at the entry: direct system calls (Linux write/read/openat/statx/getdents64/clock_gettime/nanosleep…; WASI fd_write/fd_read/path_open/path_filestat_get/fd_readdir/clock_time_get/poll_oneoff…, paths relative to the first preopened directory, wasm64 through its window). A user handler of Io replaces it. `print println eprint eprintln readStdin readAllStdin` are the library functions; the four writers take any value of the class `Display a` (instances String, Int, Nat, Bool, Char and `List a` of a Display type) and are specialised to its instance during monomorphization (C9), so `println 42` calls the Int instance directly: no dictionary, no indirect call. The prelude opens std::io (unused declarations are dropped, so this costs nothing). A module's own effect named `Io` shadows it. |
| Files and the system | `std::os` wraps the operations beyond the standard streams: each returns `Result IoError a`, the failure a negated Linux errno on every target (a WASI errno is mapped through one 77-byte table, EIO past its end). The operations that need a loop or a scratch record are runtime functions (`hi%open hi%put hi%stat hi%unlink hi%readDir hi%args hi%environ hi%clock hi%sleep`, beside `hi%out hi%writeAll hi%flush hi%writeInt hi%writeChar hi%readAll`): each has a reference form per system (Linux, WASI) and buffering (`crates/hi-mir/src/reference.rs`, `crates/hi-mir/src/io_runtime.rs`), and the build stage proves the generated function equal to it, so the runtime is validated like user code. `writeInt` and `writeChar` format in static scratch (`hi%digits`, `hi%char`) and allocate nothing; `stat` and `clock` use an arena block released before they return; `readDir` grows one string in place as `readAll` does. Freestanding and eBPF programs have no operating system: operations other than `write writeInt writeChar exit` are rejected there. |
| wasm64 | WASI preview1 takes 32-bit pointers into the exported `memory`, so a wasm64 module keeps a 32-bit window (memory 1, exported as `memory`; the program's 64-bit memory is `heap`): a call's buffers are laid out in the window from offset 16, the window grows to fit, the bytes a call reads are copied in before it and the bytes it writes are copied back to the heap after it succeeds, before the call's result is stored (the result may share its local with a buffer operand that dies at the call). |
| Buffering | stdout uses one static 64 KiB `.bss` buffer (after the constants on Wasm), guarded by a lock where threads run (each write, print and flush is atomic with respect to the other threads'), written with one system call when full and at every program exit (entry exit, uncaught throw, Err result), before any stderr message. A write that cannot fit next to the pending bytes, and is at least the buffer's size, goes out directly. Reading fd 0 writes the pending output first, so prompts appear. A trap's cold exit writes it too, at no cost on the paths that do not trap; the stack-overflow signal handler (75) does not. Program exits never abort or unwind. stderr and other descriptors are unbuffered. Separately compiled objects share no buffer and write fd 1 directly. `print_string`/`print_int` use the same path. A failed write or read exits 77 (EX_IOERR). `readAll` grows one arena string in place by 64 KiB steps. |

## C19. eBPF programs

| Choice | Decision |
|---|---|
| Program type | The entry's one parameter is a std::bpf context (`XdpMd`, `SkBuff`, `PtRegs` (x86-64 `pt_regs`), `TraceCtx`); its type is the program type. `@[section("…")]` names the attach point (required for kprobes and tracepoints), `@[license("…")]` the license (default `Dual MIT/GPL`, GPL-compatible). |
| Maps | `@[bpf_map(kind, n)] fn m : Map k v = declared` (hash, lru_hash, percpu_hash), `ArrayMap v` (array, percpu_array), `RingBuf` (ringbuf). Keys and values are Int or Nat words; the object describes each map in BTF (`.maps`). |
| Helpers | The native effect `Bpf` (std::bpf): a function calling the kernel says `! {Bpf}`, and only eBPF programs have it. Context fields are read at constant offsets checked against the program type; packet reads are bounded by a `data_end` comparison the code makes, returning −1 past the end. trace_printk's format is a string literal checked at compile time. |
| Memory | Arrays and boxed values of constant size whose address stays in their function (and, in a loop, within one iteration) live in the function's 512-byte stack frame, zero-initialized; a variable index is bounded before the access (out of bounds exits 70). |
| Not supported | Floats, threads and the heap (no allocator in the kernel): an escaping or variable-length array, or frames beyond 512 bytes along a call chain, is a `LimitError`; strings other than a trace_printk format. |

## C20. Memory-mapped I/O

| Choice | Decision |
|---|---|
| Builtins | `mmio_read8/16/32/64 c a` (the 1, 2, 4 or 8 bytes at address a, zero-extended), `mmio_write8/16/32/64 c a v` (the low bytes of v) and `mmio_barrier c`, all `! {mmio}`. |
| Authority | `c` is a capability variable live at the access, of type `cap<MMIO(base, len), Rights, Role>`: R for a read, W for a write, either for the barrier. Only the platform grants one (a parameter of the entry or of an interrupt handler); code passes it on or attenuates it. A unique capability authorizes one access, an unrestricted one any number. |
| Range | `base ≤ a`, `a + w ≤ base + len` and `a mod w = 0` are refinement obligations the kernel proves; an access it cannot prove in range and aligned is rejected (`E.ELABORATE`, `core-refinement`). |
| Code | Each access is one volatile load or store of its width (x86-64 `movzx`/`mov` through r10; AArch64 `ldrb/ldrh/ldr`/`strb/strh/str`; RISC-V `lbu/lhu/lwu/ld`/`sb/sh/sw/sd`) that no pass removes, merges, duplicates or reorders with another access, a fence or a call; the barrier is `mfence`, `dmb sy` or `fence iorw, iorw`. Every access may change memory (device DMA). |
| Targets | Freestanding targets only (`-unknown-none-elf`); a hosted, Wasm or eBPF program with a device access is rejected. |

## C21. Foreign functions (C)

| Choice | Decision |
|---|---|
| Declaration | A bodiless `@[extern("c")]` or `@[extern("c", "sym")]` function is a C function of the platform C ABI (System V x86-64, AAPCS64, RISC-V LP64D), linked statically from objects and archives (`hic --link`, hibuild's `link` attribute); several declarations may name one symbol (prototypes of a variadic function). `variadic(n)` makes the parameters after the first n the variadic ones (scalars and pointers only; x86-64 passes the vector-register count in AL). Its row must contain `ffi`, so every caller up to the entry declares it; it has no `ensures`: nothing about C code is assumed beyond its C types. |
| Types | `Int` int64_t (or an address), `{v : Int \| lo ≤ v ∧ v < hi}` with exactly an int8_t … uint32_t range the narrow C integer (results are sign- or zero-extended from the C width), `Nat` int64_t, `Bool` _Bool, `Float` double, `String` `const char *` (its NUL-terminated bytes), `Array T` of Int, Nat or Float a pointer to its 64-bit elements, a structure of scalar fields the C struct by value (in registers or memory as the ABI places it; a struct result through the hidden pointer when the ABI says so), `A -> B` a callback with an environment (a C function pointer taking the arguments and a `void *`, and that pointer), `Unit` void. Anything else is rejected at the declaration. |
| Checks | A `Nat` result is checked non-negative at the call (exit 80). A function C calls is monomorphic and takes and returns C scalars only. Freestanding programs have no C runtime: a foreign call, an export or `c_function` there is rejected (`CapForeign`). |
| HILANG called from C | `c_function f` is the address of a C-callable function running the top-level function `f` (never a local); `@[export("c", "sym")]` defines the global symbol `sym`. Such a function takes the arena over from the calling thread's arena record and hands it back on return; it never tail-calls. |
| Startup | When C code is linked, the startup object runs first: it installs the main thread's thread-local storage and thread pointer, seeds the stack-protector canary from AT_RANDOM (low byte zero), runs `.preinit_array` and `.init_array`, then jumps to `_start`. `__stack_chk_fail` exits 81. Destructors (`.fini_array`) do not run; a program ends with the exit system call, as `_exit` does. |
| Threads | Every thread has its own thread pointer, a copy of the program's thread-local storage and its own arena record (its arena pointer, limit and profile base while it runs C code), so C code on spawned threads sees its own `__thread` variables and a callback on any thread allocates from that thread's arena. A spawned function may call C and perform I/O: spawn's function row names only `alloc`, `ffi`, `io`, `par`, `shared` and std::io's native `Io` (specification §2.3 SUBSUME), and spawn performs that row. The C code's own thread safety — its global state, locks and the reentrancy of what it calls — is the C side's obligation: HILANG's data-race freedom covers HILANG values and `Shared` words, not memory C code shares between threads. |
| Memory | HILANG never dereferences a C pointer (`std::ffi.Ptr` is an opaque address passed back to C). Memory C writes is a buffer HILANG owns and lends, `std::ffi.byteBuffer n`; reads go through `byteAt`, whose bound `i < 8·len` the kernel proves, and `cString` copies the NUL-terminated text C wrote. Memory safety therefore rests on the C code staying inside what it was given, which no HILANG proof covers. |

## C22. Indirect calls and the closure ABI

| Choice | Decision |
|---|---|
| Within an object | Closures are defunctionalized: every call is direct. |
| Across objects | A closure passed to another object's function (separate compilation) or to C is two words: the code address of `closure%entry%k` (its k arguments, then the environment) and the closure itself as the environment. Every argument and the result travel as int words. A function exported with closure parameters is a wrapper taking each as its two words; applying such a closure is an indirect call. |
| Exportable | A function crosses objects when its result holds no function, each closure parameter takes and returns first-order values and performs only natively handled effects (closed row, no caller-handled effect), and it is not generic. Others are instantiated by each importer. |
| Effects | An indirect call's summary is the closure type's declared row (A10): it may allocate (building data allocates under no label), updates only the arrays passed to it unless the row has an effect other than alloc and abnormal endings, and may write anything otherwise. A `no_alloc` function cannot call a closure indirectly. |
| Code | x86-64 `lea`/`call r/m64` (`endbr64` on every address-taken function under IBT); AArch64 `adrp`+`add`/`blr`; RISC-V `auipc`+`addi`/`jalr`; Wasm: the address is the function's slot in the module's funcref table and the call `call_indirect` of the arity's type, which traps on a mismatch. eBPF has no indirect calls (limit `indirect-calls`). |
| Validation | The lifters read an indirect call with the signature and row the encoder records, a function address with its symbol; both are proved equal to the allocated MIR like any call. |

## C23. Proper tail calls

| Choice | Decision |
|---|---|
| Guarantee | A call in tail position (its result is the function's result, nothing of the caller runs after it) replaces the caller's activation on every target at every optimization level, so a chain of tail calls of any length, self or mutual, runs in bounded stack. It is a semantic guarantee, not an optimization. |
| Native | The frame is torn down and the callee jumped to; stack arguments are callee-pops, so a tail call may pass more stack words than its caller received. |
| Wasm | `return_call` and `return_call_indirect` (the tail-call proposal). |
| LLVM path | `musttail` calls under `tailcc` (x86-64, AArch64). RISC-V's LLVM has no `tailcc`: every function but the entry takes one uniform prototype (as many i64 words as the most parameters any function or indirect call has, binary64 values as their bits, unused words poison), so `musttail` holds under the C convention; words beyond the argument registers travel in the caller's outgoing stack area, which a tail call reuses, so no parameter count is a build error. |
| eBPF | eBPF has no tail jump between functions and its verifier rejects call cycles. A function's tail calls into its own strongly connected component become jumps within it: the body of each member they reach is copied in behind a header of parameter phis (self tail recursion becomes a loop, mutual tail recursion one function of loops). Other calls form an acyclic graph of at most 8 frames, so a tail call to them stays a bounded call. A non-tail call within a cycle is recursion: the `recursion` limit. |
| Effects | A tail-resumptive clause runs in place at the perform (C17), so a call in tail position after a perform stays a tail call. |
| Validation | The machine lifters prove a call in tail position only from a tail jump (`checkTailJumps`); eBPF's lifter accepts bounded calls. |
