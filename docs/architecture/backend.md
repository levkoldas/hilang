# Native backend (`internal/backend`)

`backend.Emit` compiles CORE to machine code. The compiler generates code from the pass
registry's output module: the CORE passes (frontend checks and the mid-end below) run there through
`core.RunPass`; passes implemented in this package decline on CORE ("runs in the native backend")
and are certified after emission from the counters of the backend `Report`. `Build` first
monomorphizes, then compiles closures and effect handlers away (`core.LowerEffects`, below): the
code it lowers is first order and performs no handled operation. An operation the entry performs
that no handler handles is an error (`E.UNHANDLED`, reported by the compiler before emission);
session operations on endpoints and the built-in `throw` are the only operations left, and the
backend lowers them natively.

```
registry (core.RunPass) → Monomorphize → LowerEffects (Defunctionalize, evidence translation)
→ Build (SSA with phis) → expandBitCounts → Optimize (opt ≥ 1) → contract checks → formAndNot
→ sinkPhiUpdates → destroySSA → layoutBlocks → Allocate → size budgets → ValidateModule → Encode
→ codegen static ELF
```

## Target CPU (`cpu.go`)

A build is for one exact machine: the triple and the CPU's instruction-set extensions
(`docs/spec/implementation.md` A14). `hic --target-cpu=SPEC` names the CPU: `native` (the default), a level
(`x86-64`, `x86-64-v2`, `x86-64-v3`; `armv8-a`, `armv8.1-a`, `armv8.9-a`; `rv64gc`, `rva22u64`,
`rva23u64`), or either followed by `,+feature` / `,-feature`. `native` reads `/proc/cpuinfo` and
keeps the features every core has; it exists only when the target is the host (Linux, same
architecture), so a cross or freestanding build names its CPU, and an omitted `--target` is the
host's triple. Wasm and eBPF triples take no CPU. The resolved feature list (`backend.Features`)
is part of the configuration digest, the manifest (`target_cpu`) and `hibuild`'s action platform,
so artifacts for different CPUs never share a cache entry. The backend selects instructions for
exactly those features, with no run-time detection and no fallback path:

| Feature | Instructions | Without it |
|---|---|---|
| x86-64 `popcnt` | `popcnt` | Hacker's Delight 5-2 SWAR sequence (expandBitCounts) |
| x86-64 `lzcnt` | `lzcnt` | `bsr` + `cmovz` |
| x86-64 `bmi1` | `tzcnt`, `andn` | `bsf` + `cmovz`; `xor`/`and` |
| x86-64 `bmi2` | `shlx`/`sarx`: any count register | count in CL, RCX clobbered (regfile) |
| x86-64 `avx2` | 4-lane `ymm` vector loops and reductions, `vzeroupper` after | 2-lane SSE2 |
| AArch64 `lse` | `ldaddal`, `casal` | `ldaxr`/`stlxr` loops |
| AArch64 `cssc` | `cnt`, `ctz` | NEON `cnt`+`addv`; `rbit`+`clz` |
| RISC-V `zba` | `sh3add` for indexed addresses | `slli`+`add` |
| RISC-V `zbb` | `cpop`, `clz`, `ctz`, `andn` | SWAR / smear sequences (expandBitCounts) |
| RISC-V `zicond` | `czero.eqz`/`czero.nez` selects | mask arithmetic |
| x86-64 `ibt` | `endbr64` at every indirect-branch target (the stack-overflow signal handler, exported functions); property claims IBT | no landing pads, no claim |
| x86-64 `shstk` | property claims shadow-stack compatibility (every return matches its call) | no claim |

`clz`, `bic` (and-not) are base AArch64; Wasm has `i64.popcnt/clz/ctz`; eBPF uses the
expansions. On x86-64 the ELF also records the micro-architecture level the features need
(`GNU_PROPERTY_X86_ISA_1_NEEDED`; `ibt` and `shstk` do not raise it) and, in
`GNU_PROPERTY_X86_FEATURE_1_AND`, exactly the control-flow enforcement the CPU enables: IBT with
`ibt`, SHSTK with `shstk`, neither (no such property) otherwise; `--emit llvm` names them in
`target-features`.

## Closures (`internal/core/defunc.go`)

Whole-program Reynolds defunctionalization: every lambda and every top-level function used as a
value becomes a constructor of the generated data type `Fn%` (fields: captured locals), and every
application whose head is not a known top-level function becomes `apply%k f a1 … ak`, a generated
function matching on the constructor. Under-application builds a partial-application constructor;
over-application applies the result to the remaining arguments. Closures are ordinary boxed data
and every target keeps direct calls only; a lambda reaching `Build` is an error.

Known closures (`SpecializeKnownClosures`, run right after defunctionalization): `apply%k` applied
to a closure constructor becomes that constructor's case body, its fields and arguments bound by
let; a function called with a constructor for a parameter that only reaches `apply%k` heads (or
such parameters of the functions it calls, itself included: a greatest fixpoint) is cloned for the
constructor as `f%kN`, taking the constructor's fields instead of the closure; a let-bound
constructor used only in those positions is substituted. No closure is allocated and no tag is
tested there, so a loop over a lambda — a fused `std::vector` pipeline — runs the lambda's body
inline. A constructor that escapes (stored, returned, captured, passed to another position) is
left as it is. Effect lowering then specializes each remaining `apply%k` call to the closures that
can reach it, so a call with one known closure matches a single constructor.

## Effect handlers (`internal/core/evidence.go`, `handlers.go`)

`core.LowerEffects` is generalized evidence passing (Xie and Leijen, ICFP 2021) as a CORE→CORE
translation, with every handler resolved at compile time:

- **Operation labels.** Performs, clauses and rows name an operation by its effect: `E.op`, and
  `E<T…>.op` for an instance of a parameterised effect, so effects sharing an operation name and
  instances of one effect are handled independently.
- **Evidence by specialization.** The evidence of a function is the handler of each operation it
  performs; it is known at every call, so each function is specialized per evidence (`f%eN`), and
  per the closures its parameters may hold (a closure flow analysis, polyvariant at calls), so
  `map f xs` performs what that call's `f` performs. A perform resolves to its clause at compile
  time: no evidence vector and no lookup exist at run time.
- **In-place clauses.** A clause whose every path ends in `resume k e` and that performs no handled
  operation runs where the operation is performed: its body replaces the perform (or, when large,
  is called as `clause%h%op`), with each `resume k e` as `e`. No continuation is built.
- **Handler parameters.** `handler h (s : S) : E where …` used as `handle h e0 with body` keeps its
  parameters in one arena cell per activation; clauses read it, and `resume k v with e` writes it.
  A state handler's `get`/`put` are a load and a store.
- **Yielding clauses.** Any other clause (non-tail resume, several resumes, no resume) is reached
  by yield bubbling: the perform writes the operation's tag, arguments and continuation into the
  yield cell (`[tag, k, args…]`) and returns; after a call that can yield, the caller tests the
  tag and, while it is set, composes its own rest (`Kcomp%`) and returns. The rest from a bind
  point is one join function `j%N` with its continuation constructor `K%N` of the data type
  `Cont%`, run by `cont%apply`; the normal path continues inline without allocating. The handler's
  prompt (`prompt%h%N`) runs the clause (`clause%h%op%N`) with the continuation, re-installs itself
  on `resume` and passes a yield to an outer handler on with its frame (`Kp%N`, which restores the
  handler's parameters when resumed). Only functions whose evidence holds such a clause test the
  cell (selective monadic translation). A continuation is a value, so a multishot clause resumes
  one twice; one that captures a linear value is rejected for a multishot handler.
- **Same-function handlers.** A perform under a `handle` in the same function calls the clause
  directly; an abortive clause (no resume) builds no continuation, and the rest of the handled
  computation is skipped.

## CORE mid-end (`internal/core/midend.go`)

`core.Midend` runs every pass in document order; the registry runs each one alone through
`core.RunPass`. Fact-driven rewrites after the kernel admits the module. Facts are path conditions, lengths of
let-bound arrays and, inside a specialized clone only, a `requires` precondition; every decision is
an arithmetic certificate the kernel's prover replays.

| Pass | Rewrite |
|---|---|
| bce | `array_get`/`array_set` with a proved `0 ≤ i < len(a)` use the unchecked primitives |
| inplace-update | `array_set` on a linear or freshly built array updates in place |
| lifetime-place | a linear array's single read releases it (`array_get%last`) |
| proof-rewrite | dominating reads are reused; identity casts erased |
| smt-peephole | branches and comparisons decided by the facts are folded |
| contract-specialize / pre-minversion | `f%spec` optimized under `requires`; proved call sites call it, the rest are guarded. The precondition is instantiated with the arguments it names: a closure argument it does not name is irrelevant, an array argument enters through its length (`len(array_set d i v) = len(d)`, `len(array_new n x) = n`), so a self-recursive loop's own call proves it and the loop stays in its clone |
| effect-fuse | `@[state]` effects: get after put is the put value, overwritten puts disappear |
| atom-linearize | atomic sections over exclusively owned arrays are marked fence-free |
| cap-strip | unread capability parameters and implicit type parameters are erased with their arguments |

## Memory, data and I/O

- Arrays (`array_new/len/get/set`) and strings live in a bump arena (R14/R15 on x86-64, x27/x28 on
  AArch64, s10/s11 on RISC-V, two globals on Wasm). Natively it is one anonymous mapping reserved
  at startup with `MAP_NORESERVE` (64 GiB, halved while the kernel refuses, down to 4 MiB): pages
  are committed on first touch, so the arena grows with no code on the allocation path. Wasm starts
  with 4 MiB and `memory.grow`s by the missing pages or its current size, whichever is larger.
  Allocation checks capacity without overflow (exit 71); out-of-bounds accesses exit 70. `region r where e` takes a
  heap mark and resets it at exit unless the result may hold arena memory (region-arena); a linear
  array released at the arena top is popped (lifetime-place). eBPF rejects allocating programs.
- Data values are words (`data.go`): enums are tags, single-field types their field, `@[repr(sentinel, n)]`
  options use n for the empty case, `@[repr(packed, b)]` packs tag and proved-range fields, all
  else are arena blocks with a tag word only for multi-constructor types.
- Strings are UTF-8 bytes: a length word, then the bytes packed eight to a word and NUL-terminated
  (`strings.go`); a string value points at its first byte. `string_len/byte/concat/slice/eq` and
  `print_string` work on bytes.
- System calls are one op, `OpSys` (`sys.go`): `write`, `read`, `open` (openat with `AT_FDCWD`,
  read-only) and `close` map to Linux numbers per target and to WASI preview1 `fd_write`,
  `fd_read`, `path_open` (against the first preopened directory) and `fd_close`. WASI preview1
  passes 32-bit pointers into the memory exported as `memory`: a wasm32 module's own memory (iovecs
  and result words at the arena pointer, or after the constants without an arena); on wasm64 a
  second, 32-bit memory (the WASI window, memory 1; the program's 64-bit memory is exported as
  `heap`). A wasm64 call copies its buffer or path into the window with `memory.copy` (and a read's
  bytes back on success), growing the window to fit (exit 71 if refused); one call moves at most
  1 GiB, a larger request being a short read or write. Wasm modules are WASI commands
  exporting `_start`. `file_open`/`file_close` return −1 on any failure, `file_read` an empty
  string.
- The entry ABI and standard I/O follow `docs/spec/choices.md` C12 (`entry.go`, `io.go`). `OpArgv` is the
  argument block: the initial stack pointer natively, and WASI `args_get` on Wasm. Int/Nat
  parameters are parsed in IR. std::io's native `Io` effect and `print_string`/`print_int` write
  standard output through a static `.bss` buffer, flushed at program exits.
- `print_int` writes through that buffer; session endpoints from
  `channel_new`/`channel_peer` are FIFO buffers (send to a full buffer exits 72, receive from an
  empty one 73); atomic sections over shared arrays are fenced (mfence, dmb ish, fence rw,rw,
  atomic.fence) and unfenced over exclusively owned ones; the built-in `throw`
  leaves from a cold block: an `exn<Int>` exits with the thrown value, an `exn<String>` writes the
  string and a newline to standard error and exits with status 1.
- `array_prefetch a i` (placed by prefetch-place) is `OpPrefetch`: `prefetcht0 [a + 8i]` on
  x86-64, `PRFM PLDL1KEEP` (unsigned, unscaled or `LSL #3` register offset) on AArch64,
  `prefetch.r 0(a + 8i)` on RISC-V when the CPU has Zicbop (rva22u64 and rva23u64 do; `+zicbop`
  otherwise), nothing on Wasm and eBPF, and `@llvm.prefetch` through LLVM. It has no result,
  never faults and changes no observable state: dead-code elimination keeps it, every analysis,
  the value graphs and the symbolic evaluator treat it as a no-op (it threads no world), and the
  machine-code lifters skip the instruction like a `nop`.
- `numa_bind node n` (numa-place) is an `mbind` of the pages from the arena pointer's 64 KiB
  boundary to n bytes past it (`MPOL_PREFERRED` on the node, `MPOL_MF_MOVE`), the node mask in a
  scratch arena word released at once; its result is ignored. `Io.poll fd` (poll-vs-intr) spins on
  `ppoll` of one `POLLIN` descriptor with a zero timeout until it returns other than 0 or −EINTR.
  Both are Linux system calls; Wasm and eBPF emit nothing, and freestanding code replaces them
  with their no-op results. `generation_check g e x` exits with 79 from a cold block unless g = e.

## Integer arithmetic and traps (`docs/spec/choices.md` C1, C2)

`+ - *`, unary `-` (`0 - x`) and `pow` on `Int` are checked: Build emits `AddChecked`,
`SubChecked`, `MulChecked` (power: checked multiplies of base^j, j ≤ exp), which exit with 74 when
the signed result leaves [−2^63, 2^63). `+% -% *%` are the wrapping `Add Sub Mul`. `/` and `%`
truncate; Build guards them with branches to cold exits (zero divisor: 76; divisor −1 negates
with a checked subtraction, so MinInt / −1 exits 74, and `%` yields 0), so `Div`/`Mod` never fault;
`div%unchecked`/`mod%unchecked` (emitted by the CORE mid-end after a proof) are bare. Constant
folding (`backend.EvalPrimitive`, also the compiler's compile-time evaluator) never folds a
trapping operation; it traps at run time. x86-64 encodes checks as the flag-setting instruction
plus `jo` to one out-of-line exit per function (never `lea`); AArch64 as `adds`/`subs` + `b.vs`
and `smulh` compared with the product's sign + `b.ne`; RISC-V, Wasm and eBPF get them as MIR
before allocation (`overflow.go`: `(b<0) ≠ (a+b<a)`, constant-operand bounds, `mulh` on RISC-V,
an exact quotient test elsewhere). The range analysis (`ranges.go`) proves checks redundant and
makes them wrapping; the vectorizer and the tail-recursion accumulator only take wrapping
operations; a call is deletable when unused only if its callee is pure and cannot exit
(`removableCalls`).

The entry installs a SIGSEGV/SIGBUS handler on a 64 KiB alternate signal stack (`mmap`,
`sigaltstack`, `rt_sigaction` with SA_ONSTACK, raw system calls) that exits with 75 on x86-64,
AArch64 and RISC-V (`installStackGuard`, `sys.go`): Linux keeps a guard gap below the main stack
and maps the arena below the stack's rlimit gap, so running off the stack faults into the
handler. A spawned thread maps and installs its own alternate stack (clone with CLONE_VM clears
it; the handler is shared). The AArch64 and RISC-V sequences are position independent, so the
lifter matches the entry's guard word for word as an axiom. Wasm uses the engine's native
stack-exhaustion trap.

## Floats

`Float` is IEEE-754 binary64. Operators on Float operands elaborate to their own primitives
(`fadd`…`fge`, `fneg`; `core.FloatPrim`), never to the Int ones, so integer reasoning (linear
arithmetic, the e-graph's algebra) cannot touch them; Int and Float never mix implicitly
(`float_of_int`, `int_of_float`, `float_sqrt`, `float_bits`, `float_from_bits`). The register
allocator has a floating-point class (`assignClasses`): a value that only binary64 operations (or
moves) define and read is allocated to XMM0–13, v0–v15/v18–v31 or f2–f31 and used in place (memory
operands directly on x86-64, `ldr d`/`fld` from spill slots); any other value is a 64-bit bit
pattern in a general register, moved into the scratch FP registers (XMM14/15, d16/d17, ft0/ft1)
by the operation that needs it. LIR signatures carry a class per parameter and result
(`Function.Params`, `Result`: `ClassInt` or `ClassFloat`, from the declared types; MIR text
`func "f" (int, float) -> float`): Float parameters and results travel in the §5.1 FP argument
registers (XMM0–7, v0–v7, fa0–fa7, counted separately from the integer ones; the rest go to the
stack in parameter order, `regFile.argLocs`), and the allocator puts parameters, call results and
arguments of class Float in the FP class, so a binary64 crossing a call never visits an integer
register. A function a spawned thread enters keeps an all-Int signature. The LLVM path passes
`double`. Wasm uses `f64.reinterpret`. Rounding is to nearest-even everywhere (RISC-V names it in every instruction);
`int_of_float` truncates, saturates and maps NaN to 0 on every target (fix-ups after `cvttsd2si`
and `fcvt.l.d`; `fcvtzs` and `i64.trunc_sat_f64_s` already behave so). Constant folding uses the
same semantics but never folds a result that is NaN, whose payload differs between targets. eBPF
rejects floats. `testdata/floats.hi` checks the semantics on every executed target.

## IR (`types.go`)

- Values: `NoValue` (zero), `VReg`, `Immediate`, `StackSlot`. 64-bit two's-complement words.
- Ops: Mov Add Sub Mul MulHi UMulHi Div Mod And Or Xor Shl Sar SetEq..SetGe Select Call ParseArgv LoadParam Phi,
  Popcnt Clz Ctz (the `popcount`/`clz`/`ctz` builtins; clz and ctz of 0 are 64) and AndNot (formed
  only for targets with an and-not instruction).
  `Call` takes any number of arguments in `Args` (`forEachUse` visits them, so every pass sees them).
  FAdd FSub FMul FDiv FSqrt FEq FNe FLt FLe IntToFloat FloatToInt are IEEE-754 binary64 operations on
  bit patterns held in ordinary registers (see Floats).
  AddChecked/SubChecked/MulChecked exit 74 on overflow; Div/Mod operands never divide by zero or
  MinInt by −1 (Build guards them); shifts use count mod 64; Sar is arithmetic; compares are signed.
  `Select` is `(A Cmp B) ? C : D`. `MulHi`/`UMulHi` (the `mulhi`/`umulhi` builtins: high word of
  the signed/unsigned 128-bit product) are one instruction on targets in `targetHasMulHi`;
  `expandMulHigh` (`bitops.go`) rewrites them into four 32-bit products on Wasm and eBPF.
  A `match` of an Int against at least four literal keys whose arms are all constant words, with a
  default arm and keys filling at least 2/5 of their range, is a range test and one load from a
  constant-pool word table (`lookupTable`, `build.go`; not on eBPF, which has no constant pool).
  RegionEnter/RegionExit/FreeTop (MIR only) make regions and linear last-use release explicit;
  `expandRegions` (`regions.go`) lowers them to arena operations before SSA destruction.
  Every opcode's operand shape is in `opShapes` (`opshape.go`).
- Terminators only in `Block.Term`: Return, Exit, Branch, If (`Cmp` on A, B; `CondNZ` tests A ≠ 0).
  `Build` branches on a comparison's operands (`if.le n k`) when the condition is the comparison it
  just computed, so loop tests are compare-and-branch from the start, not a materialized flag.
- SSA invariants hold from Build until `destroySSA` (`ssa.go`): one definition per register,
  phis at block heads keyed by predecessor label, no parallel edges.

IR layers: MIR is `Function` in SSA form. `(*Function).String` is its lossless canonical text
(`print.go`; `ParseFunction` in `parse.go` inverts it) and `Hash` its content address. MIR is checked
after Build, after every optimization round, after inlining, after superoptimization and before SSA
destruction by `verifySSA` (`ssa_verify.go`: operand and terminator shapes, parameter indices and
loads at the entry head, SSA dominance, fact indices; linear after one dominator analysis),
`verifyCalls` (targets and arity), `verifyTypes` (`valtype.go`: the inferred int/ptr/f64/word lattice
admits no pointer used as a float, float used as an address or non-pointer region token) and
`verifyRegions` (`regions.go`: no value allocated in a region, or released by `FreeTop`, is used
after the release, and no region value escapes through a store). LIR is the same type after
`destroySSA` and `Allocate`, without effect rows, checked by `ValidateModule` (`validate.go`):
operand shapes, call arity, reachability, definite assignment of registers across clobbers and
register typing (`checkLIRTypes`, TAL-style block preconditions whose text is hashed into the
validation hash). `interp.go` is the reference interpreter all validation runs on.

## Optimization pipeline (`api.go`)

**Policy: the binary over the compiler.** Compile time is spent freely for a better binary. No
optimization or feature is left out, gated off by default or cut short because its gain is
small or its cost in compile time is large: the default level is `--opt=4` (everything,
including superoptimization and PBQP allocation), e-graphs and tensor e-graphs saturate to a
fixpoint, memory forwarding walks whole definition chains, the inlining plan searches up to
2^28 evaluations, superoptimization covers every block, and every pass of every function is
proved. The remaining limits are memory bounds on graph sizes, termination bounds on rewrite
rounds, and cost models that weigh binary size and speed (unrolling, if-conversion, inlining
growth) — none trades binary quality for compile time.

Bottom-up over call-graph SCCs (Tarjan). Each function's pipeline is the persistent `Optimize`
query of the backend's query spine (`spine.go`): keyed by the function's canonical text and its
context (target, CPU, level, laws, and per callee its text hash, purity, mod/ref summary and call
class), stored with its report delta and validation records in the compile's content-addressed store
(`hic --cache-dir`). Within it the aegraph runs as the `EGraph`, `Saturate` and `Extract` queries and
the CFG rewrites as the `CFGEquality` query. Per function, to a fixpoint:

| Pass | File | Algorithm |
|---|---|---|
| CFGEquality | spine.go, cfg_egraph.go | simplifyCFG, if-conversion and tail recursion to their own fixpoint, then block-level equality saturation (cfg-egraph): e-classes are continuations, e-nodes block shapes; congruence closure merges bisimilar blocks (empty-jump bypass, if with congruent successors → jump, cross-jumping of identical block-local tails within one loop), and return/exit blocks of ≤ 4 instructions are duplicated into jumping predecessors when the loop-weighted jump costs more than the copy |
| simplifyCFG | simplifycfg.go | branch folding, block merging, empty-block bypass, return duplication, jump threading |
| if-conversion (branch-shape) | ifconvert.go | diamonds/triangles/return pairs with ≤ 4 cost → `Select` (CMOV) |
| tail recursion | tailrec.go | loops with parameter phis; accumulator recursion for add/mul/and/or/xor |
| SCCP | sccp.go | Wegman–Zadeck |
| ranges | ranges.go | interval analysis over SSA with widening/narrowing, refined by dominating branch conditions: checked ops proved in range become wrapping, decided branches and comparisons fold |
| aegraph | aegraph.go, rules.go | hash-consed e-graph saturated by its rewrite rules (folding, identities, reassociation, strength reduction, signed magic division, user laws) with egg-style deferred rebuilding, to a fixpoint (bounded only by `egNodeBudget`, 2^20 nodes; proof unfolding to depth 16); every rule instance enters only when proved over both sides by `bv.Equivalent` (ring normal form, complete for commutative-ring identities, then a BDD) or, for constant division, when its magic triple satisfies the Granlund–Montgomery bound (`bv.MagicValid`) and the emitted quotient is the Granlund–Montgomery template (`bv.DivisionMatches`); user laws are recorded as `ring` claims; every union carries a proof-forest edge (rule claims, congruence or constant folding; `egraph_proof.go`, after Flatt et al., FMCAD 2022) and the Extract query certifies only what the extracted code relies on: the explanation of each original node against its extracted member, constant folds as `fold` claims; a function's e-graph is merged, proof forest included, into one global saturated e-graph per laws and target shared by every function, module and build (`egraph_merge.go`, kept in the query store, compacted beyond `egBaseBudget` (2^17) nodes to half the budget — the classes the last function used plus the newest rest — so compaction runs at most once per `egBaseBudget/2` new nodes; the decoded base is memoized in process by content hash (`egraph_cache.go`) and each function merges into a clone), and extraction is demand-driven from the function's own classes, so earlier rewrites are reused across functions, edits and compilations — output may therefore depend on the cache's history, and `hic --repro` compiles without a persistent cache; Knuth extraction on critical-path latency, Click GCM placement guarded by down-safety, with lazy-code-motion style phi merges at joins (GVN, LICM, PRE without speculating multi-cycle operations), compare/branch and compare/select fusion, pure-call CSE |
| induction variables | indvars.go | chains of recurrences; closed-form exit values; dead loop deletion |
| full unrolling (unroll-by-grade) | unroll.go | LCSSA + peeling of loops with constant trip count ≤ 8 |
| DCE | dce.go | mark-sweep over SSA, calls to pure callees that cannot exit deletable |
| redundant calls | effects.go | dominator-scoped value numbering of deterministic calls (effects only exn/throw/raise/div, no memory reads, writes or allocation) |
| vectorize / simd-synth | vector.go | canonical array loops (maps, and add/xor/or/and reductions) split into a SIMD body over the target CPU's lane count (4 with AVX2, else 2) and the scalar loop as epilogue, run every round so loops made by tail recursion qualify; lane programs: the scalar body's own chain of lane operations, unless an enumerated program (proved by ring normal form or BDD) is cheaper (SSE2/AVX2, NEON, SIMD128); the 64-bit lane multiply is `i64x2.mul` on SIMD128 and a `pmuludq` sequence on x86-64 (none on NEON) |
| memory forwarding | memssa.go | Memory SSA over the whole function: loads walk their memory state's definition chain to a store of the same word (forwarding) or a dominating load (reuse), through phis whose inputs agree; alias-eliminate from origin sets (allocation sites, parameters, unknown) with escape analysis and byte ranges, modref-precise from module-wide mod/ref summaries (written parameters, indirect writes, captures) |

A `bdd` proof (`bv.ProveEqual`, which the certificate checker runs too) first abstracts the
products whose BDDs grow exponentially with the word size — every outermost product of two
non-constant words and every high product (`mulhi`, `umulhi`) — to fresh variables, structurally
equal products to the same one. An identity proved for every value of those variables holds for
the products' values. When the abstract proof fails, 32 of its counterexamples are evaluated on
the original sides; a difference refutes the claim at once, and only when none differs is the
claim decided by the BDD of the products themselves.

Translation validation (`validation.go`, `symbolic.go`, `valuegraph.go`, `internal/vg`): every
optimizer pass records its before/after hashes and rule claims. Functions in the pure, loop-free
integer subset are encoded as gated-SSA bit-vector expressions of their parameters (outcome kind
and value); each pass on such a function is proved by `bv.Equivalent` and records `ring`/`bdd`
claims. Other unallocated code — loops, memory, calls, division — is proved by value-graph
translation validation (Tristan, Govereau and Morrisett, PLDI 2011): both functions become one
gated-SSA value graph (mu/eta for loops, a world value threaded through effects, so traps and
termination stay observable), normalized by constant folding, gamma, invariant mu/eta, memory
forwarding, ring normal form, fingerprint-then-prove bit-level identities (add/sub/mul/mulhi/
and/or/xor/andn/shift/comparison/gamma cone, cut at depth 6, is evaluated on 8 fixed SplitMix64 atom assignments; equal signatures of
different classes are proved exactly by enumerating the atoms over 0 and ^0, at most 256 proofs
per pass, run once the other rules are stuck; cones with arithmetic, comparisons, shifts or
gammas are proved by `bv.Equivalent`) and congruence over
FNV-1a integer hash-consing, and compared by coarsest bisimulation (Valmari and Lehtinen's
partition refinement, re-run, up to four times, with equally labelled commutative operands ordered by block); a
proof records a `value-graph` claim (for every pass of every function, whatever its size).
The graphs do not depend on block order or labels: joins, reach and exit conditions are ordered
by a structural hash, checked add/multiply operands commute, and an exit block outside loops is
read once per path reaching it through unconditional jumps (`exitPaths`), so one return shared by
a join meets the same return duplicated into its predecessors however long the chain of jumps.
A two-predecessor join whose edges are `R ∧ a` and `R ∧ ¬a` (the two sides of one branch) is
`gamma(a, x, y)`, as in gated SSA: the block runs only under `R`, and a value where it does not
run is never observed. This makes a diamond and its if-converted `select` meet. A function's
outcome is a `choice` among its exit events (exactly one happens): its (condition, value) pairs
form a set, compared in a canonical order. The prover also unions bisimilar classes globally
once the cheap rules are stuck (equal loops built for the two programs meet before rules
needing equal operands). Normalization runs for at most 16 rounds. The last round runs
global bisimulation and fingerprint proofs even if the cheap rules are still making progress.

It flattens each class's and/or chain once per round into a sorted operand set, memoized per
class for the round (each set S of a class c satisfies c = ∧S, whatever was being expanded
when it was computed). A class met again while it is being expanded stays an operand:
`y = y ∧ x` only says that y implies x. The set's constants fold into one, an absorbing
constant decides the chain, and the identity drops out (1 for `and` over 0/1 values). Over 0/1
values, `x ∧ ¬x` is 0, `x ∨ ¬x` is 1, and `(X ∧ c) ∨ (X ∧ ¬c)` is X however the conjunctions
associate. It folds `x − x`, `x ⊕ x`, `x < x`, `x = x` and the like. The graph builder writes
`x − c` for a constant c as `x + (−c)`, so a loop counting down meets its RISC-V encoding
(`addi` only).

A division, remainder or checked operation the builder made pure (it cannot trap or overflow)
folds like any pure operation. A load is forwarded from a store to the same word: addresses
compare as `base + 8·(index + k)`, with constant multiples of 8 moved out of the base. Indices
that differ by d are distinct words only when 8·d ≠ 0 mod 2⁶⁴.

It applies gamma rules (`internal/vg/gamma.go`, `choice.go`):

- A negated, conjoined or disjoined 0/1 condition is decomposed into nested gammas.
- A gamma inside an arm on the arm's own condition is decided.
- A choice between two applications of one operation becomes the operation of the choices. This
  covers calls and effects, whose world operands are chosen by a world gamma.
- Choice pairs `R ∧ c ↦ a`, `R ∧ ¬c ↦ b` join into `R ↦ gamma(c, a, b)`, and split back
  (normalized again). With `a = b` they join into `R ↦ a`. This proves if-conversion of exits.

Only the first choice member of each class, and the choices of the graph itself, are rewritten.
Re-deriving variants of variants built new conditions every round and never reached a fixpoint.
Rule-built nodes name their operands by class, so re-deriving a node finds it again. Loop rules
(`internal/vg/loops.go`):

- A world `eta` whose world is invariant is that world when some disjunct of the exit test is
  a ±1 counter tested against an invariant bound it cannot pass without reaching. This proves
  deleting a terminating loop.
- A value eta is any loop-invariant member of its operand's class.
- The rest: a counter `k = mu(0, k + 1)` leaves a loop exiting on `k ≥u E` at `E`;
`eta(c, v)` is 1 for `v ≡ c` and 0 for `v ≡ ¬c` or a conjunction with `¬c`; an eta distributes
over a pure operation with one loop-invariant operand; an accumulator `a = mu(x, a ⊕ g)` (⊕ add,
xor, or, and; `g` independent of `a`) is `x ⊕ mu(ε, a′ ⊕ g)`; `k <u E` implies `k <s N` when the
BDD proves `E = 0 ∨ 0 ≤ E ≤ N` over E and N alone; and a loop whose exit test, simulated on its
counters, leaves within 16 iterations unfolds one iteration at a time (`eta = σ(v)` when it leaves
at the first iteration, else the eta of the loop shifted by one: each mu `mu(i, n)` becomes
`mu(σ(n), τ(n))`), which proves full unrolling. Self calls in tail position are read as
loops (`tailCallsAsLoops`): a new entry carries the parameters through header phis, also for a
call returned through a join of phis and for the accumulator form `ret r ⊕ o` of an associative,
commutative `⊕` with identity (add, mul, and, or, xor), whose unfolding `o₀ ⊕ o₁ ⊕ … ⊕ b` is the
accumulating loop; so tail-recursion elimination is proved. Inlining is proved on both sides with
every call to a non-recursive function of the module expanded by a reference inliner
(`expandCalls`: the block split at the call, the callee's blocks under fresh labels and registers,
parameter loads reading the arguments, returns joining at the continuation, exits kept).
Vectorization is proved by strip mining (`stripmine.go`): the vectorized function with each
`OpVector` replaced by its reference loop (`expandVectors`: lanes `j <u D`, the lane program per
element, a reduction folded from its identity) is compared with the original whose loop first runs
a copy that also leaves when `k ≥u D` and then continues in the loop itself (`stripMine`; `while c:
F` is `while c ∧ c′: F; while c: F` for any `c′`). The vector count is `n & −L` for `n ≥ 0` and 0
otherwise (`vectorCount`), so the copy's exit test reduces to `k ≥u D` by the bounded-index rule.
Layout is
proved by a `block-order` claim: the after function is the before function's blocks, by label and
text, permuted with the entry block first (MIR control flow names its targets, so only the
entry's position carries meaning). Proofs are memoized process-wide by the pair of canonical
text hashes (`proofMemo`, cleared past 256 MB of payloads): every prover is a deterministic
function of the two texts, so another optimization level or module meeting the same change reuses
the proof. A change no prover proves is also run in the interpreter on 16 argument vectors
(before and after, each calling itself); a difference is a "changed behaviour" error, while
finding none leaves the change unproved. Register allocation is validated by Rideau and Leroy's equation dataflow
(`regalloc_check.go`), aligned exactly by the allocator's witness of the moves it deleted
(`Function.regallocDeleted`), recording an `equations` claim (key, before, after, witness). Each
`optimizeFunction` call, inlining, superoptimization, region expansion, SSA destruction, layout and
and-not formation are proved the same way when possible. Before the value-graph prover runs, an
unproved change is searched for a counterexample: both functions run alone in the interpreter on
the boundary and splitmix64 argument vectors of the interpreted disproof; a self call runs the
same version, and a call to another function, a constant's address, a fault of an unchecked
operation or 20 000 instructions decide nothing. Outcomes that differ refute the change, which is
refused without the prover; when every run of both returned or exited alike and the module has no
constants, the interpreted disproof of an unproved change would repeat those runs and is skipped.
Every change is proved or refused: an
optimization neither the provers nor its own claims (e-graph rule proofs, superoptimizer BDD
proofs, the range invariant) prove is undone and counted in `Report.ChangesRefused`; a symbolic
counterexample is an error. The range analysis records a `ranges` claim: the function before and
after and the post-fixpoint as an invariant (an interval per value). Its checker does not re-run
the analysis (no fixpoint iteration, widening or narrowing — proof-carrying abstract
interpretation after Besson, Jensen and Pichardie): in one pass over the reachable blocks it checks
that every claimed interval contains its definition evaluated over the claimed operand intervals,
refined by the branch conditions on the dominating edges (for a phi, on each incoming edge) — the
induction step of a loop invariant such as `0 ≤ i ≤ n − 1` from `i < n` and `i + 1` — and that the
after text differs from the before text only by checked operations the invariant keeps in range
made wrapping, comparisons with one possible value replaced by it, decided branches made jumps,
and the unreachable blocks and phi arguments that leaves dropped. The build stage (CORE to MIR)
is validated against the reference lowering (`reference.go`): a direct syntax-directed
translation of the first-order CORE the builder accepts, one fixed MIR shape per construct — no
constant or condition folding, no lookup tables, no fused compare-and-branch, the division guard
always emitted, a phi at every join. It shares with the builder only what defines the operations
(the data layout and patterns, the builtins' expansions, the program exit, the emission
primitives) and the skeleton of `build` (monomorphization, defunctionalization, naming,
reachability, runtime functions); the entry wrapper parses Int and Nat arguments by its own
transcription of `docs/spec/choices.md` C12 (`refArgument`), and the runtime functions (`hi%out`,
`hi%writeAll`, `hi%flush`, `hi%writeInt`, `hi%readAll`) have reference MIR forms
(`reference_runtime.go`). Each built function proved equal to its reference lowering (the same
text or by value graph; a checked operation or division whose operands the graph shows constant
and harmless is pure there) claims `reference-lowering`; the module's claims share one payload,
the encoded CORE module, target, CPU and constants and the proved functions' texts, and the
checker rebuilds the reference lowering from that CORE and proves every text again. Tensor
expressions are not covered. A lowering stage cannot be undone: a build-stage function not
proved equal to its reference lowering and an unproved lowering record
`PassValidation.Unverified` with the reason and no claim for the change, and the compiler reports
their passes `unverified`, never certified; a changed record without a claim fails the
compilation.

Machine code is validated after encoding (`mcvalidate.go`, `mclift.go`, `mclift_aarch64.go`;
`EncodeObject` locates functions and blocks). Every x86-64, AArch64, RISC-V and eBPF function is
decoded by an independent decoder (`golang.org/x/arch` x86asm/arm64asm/riscv64asm, plus
`decodeBMI` and `armUndecoded` for the VEX BMI, CSSC and LSE instructions it lacks, and
VZEROUPPER's length, which it gets wrong; eBPF by the RFC 9669 instruction format,
`mcvalidate_rv64.go`):
every byte must decode, blocks start on instruction boundaries, jumps land on boundaries or
function starts, calls on function starts — a failure is an encoder bug and aborts the build.
The decoded code is then lifted by its architectural semantics into allocated MIR over machine
registers (one block per machine basic block; flags as the last compare's operands; prologue
and epilogue checked against the frame and skipped) and its value graph (`valueGraphAllocated`:
registers start as `entry` values, calls clobber the ABI's caller-saved registers, division is
one `idiv` effect) is proved equal to the allocated MIR's: a `machine-value-graph` claim. The x86-64 runtime sequences
with internal control flow — arena reservation, argument parsing, allocation and the AVX2 fill
and copy loops of `OpVector` (r10 counting 32-byte steps down to 0, a scalar broadcast to ymm2 or
a source loaded into ymm0, then `vzeroupper`; afterwards r10 is 0 and r11, xmm0 and xmm2 are
unknown) — are lifted as axioms (`mclift_runtime.go`, like a verified compiler's builtins):
matched exactly, opcode, register and constant, as their MIR operation. Byte loads and stores (`lea r10, [base + index]`
then `movzx r32, byte [r10]` or `mov byte [r10], r8`) lift to `loadb`/`storeb` of base and
index. The AArch64 lifter (`mclift_aarch64.go`) covers
immediate forms (movz/movn, logical and add/sub immediates, lsl/asr), checked arithmetic
(adds/subs + b.vs, smulh/mul/cmp + b.ne to the overflow exit), byte loads and stores, constant
addresses (adrp + add), the callee-saved pairs and the entry: its stack guard and arena mapping
as axioms, `add xN, sp, #frame` as the argument block. The RISC-V lifter (`mclift_rv64.go`)
covers the base, M, Zba and Zbb integer instructions, loadImm constants, set-on-compare
(slt/seqz/snez/xori), element and byte addresses, both select forms (Zicond czero pairs and mask
arithmetic), calls, spills, frames and the entry's runtime sequences. The eBPF lifter
(`mclift_bpf.go`) covers ALU64, lddw, jumps, bpf-to-bpf calls and r10 spill slots. Exits the
encoders make (overflow, arena exhaustion) call `hi%flush` first when the module buffers its
output; the lifters treat that call as part of the exit. Code outside the lifted subset
(vector programs other than x86-64 AVX2 fill and copy, floats, system calls other than exit, division traps) records a `decoded` claim,
re-checked structurally (its payload lists the calls into other objects, whose fields the
linker fills). `hic --json` reports the functions of each kind in the `I.BACKEND` facts
`machine_proved` and `machine_decoded`. The structural check found the spawn sequence's
failure branches overflowing rel8 (now rel32). The records (`Report.Validation`)
become one `cert.ReflCert` per backend pass in the compiler, whose `bdd`, `ring`, `fold`,
`magic-division`, `value-graph`, `machine-value-graph` and `tensor-rule` claims
`ReflCert.Verify` re-checks, and its `equations`, `ranges`, `decoded`, `block-order` and
`reference-lowering` claims through the backend's `ClaimCheckers`.

Between SCC visits, callees are inlined (`inline.go`) as planned for the whole call graph by
`planInlining` (`inline_plan.go`), re-planned before each caller with the current (already
optimized) callee sizes and the processed callers' calls pinned: per legal caller→callee edge,
inline or keep, minimizing total live code size plus 6 × the loop- and profile-weighted call count
of kept edges, under the caller cap and size budgets — exhaustively up to 20 free edges, beyond by
branch-and-bound with an admissible bound from the better local-search incumbent, stopped after
2^28 evaluations; `Report.InlinePlansExact` counts the plans proved optimal. Opt ≥ 3 (the default is 4) adds BDD-verified superoptimization of every block, hot or cold, over
windows of two to four instructions
(`superopt.go`).

After optimization (`analysis.go`): constant_time functions may not branch on, address with, divide
by or pass to non-constant-time callees their secrets (ct-restrict; ct-branchless if-converts every
convertible branch); flow contracts are re-verified on the IR after every round (flow-check-ir);
no_alloc functions and their callees contain no allocation; per-function worst-case instruction
and cycle bounds go into the report (grade-propagate, wcet-report): loops with a constant trip
count from the induction-variable analysis cost trips × their longest iteration, collapsed
innermost first so nests multiply; on Linux targets the entry wrapper's loops that walk a
command-line argument to its NUL are bounded by MAX_ARG_STRLEN (131072 bytes) per argument;
other loops and recursion are ω. Grades are named by source declaration (a worker by its
function's name, the entry wrapper `main$entry`); a user function inlined away keeps the grade
of its optimized body just before its removal;
`@[size(n)]` bounds the encoded bytes and inlining. Contract-checked functions are not inlined.

## Threads and atomics (`concurrency.go`)

`spawn f x` maps an 8 MiB stack and `clone`s a thread (CLONE_VM…THREAD with PARENT_SETTID and
CHILD_CLEARTID on a task block's tid word); the child maps its own arena, runs `apply%1(f, x)`,
stores the result and `exit`s, after which the kernel clears the tid and wakes `join`, which waits
with FUTEX_WAIT. Programs leave with `exit_group`. Threads share values and `Shared` words, which
only `atomic_get/set/add/cas` access, so programs are data-race free and seq_cst atomics give
sequential consistency. Atomics follow the C11 seq_cst mappings: x86 mov/xchg/lock xadd/lock
cmpxchg (checked against the x86-TSO model of `domains/weakmem` over all two-thread litmus
programs), AArch64 ldar/stlr with ldaddal/casal on LSE CPUs and ldaxr/stlxr loops otherwise,
RISC-V fences, amoadd.d.aqrl and lr/sc, Wasm
i64 atomics. Wasm has no threads under WASI preview1: `spawn` runs the function to completion.

## Domain artifacts (`internal/compiler/domains.go`)

`hic --emit qasm|qnode|magic|surface|snn-ir|neuro|analog|spirv|proverif|qnn-milp|r1cs|plonk|ivc|fhe|mpc|verilog|mealy|cgra|p4|rt-schedule|rt-evidence|edge-placement|energy-placement|failover-plan|llm-grammar` lowers the module's single domain
program instead of compiling it. The emit modes are the emitter tables of the domain pass files
(`passes.DomainEmits`), each validating its artifact: OpenQASM 3 for a quantum circuit (read
back by `quantum.ParseQASM`; tests also run the reference `openqasm3` parser), the R1CS of a ZK
circuit as JSON (its witness checked) or its PLONKish arithmetization (gates qL·a + qR·b + qO·c +
qM·a·b + qC = 0 and the copy permutation σ, checked on the witness), and Verilog for an HLS
design, simulated against the design's dataflow (tests also simulate it with Icarus Verilog).

The arithmetic artifacts are compiled from ordinary total functions, read through the data-flow
graph of `internal/domains/dfg` and selected by an attribute:

| Attribute | Artifact | Validation |
|---|---|---|
| `@[zk]` over Int | `r1cs`, `plonk`: parameters are the private inputs, the result the public output `out`; `+ − ×` and the `std::field` operations are circuit operations | witness satisfies every constraint; the circuit agrees with the function's evaluation on sample inputs |
| `@[ivc(n, s₁, …, s_k)]` over k Ints | `ivc`: the step (x₁, …, x_k) ↦ (x₂, …, x_k, f(x)) run n times from s and Nova-folded into one relaxed R1CS instance | every step and the folded instance satisfied; the final state is the function iterated |
| `@[fhe]` / `@[fhe(η, ρ)]` over Bool | `fhe`: DGHV Add/Mul gates with a static noise bound per wire | encrypted evaluation decrypts to the function's result on every input, noise within its bound |
| `@[mpc(n)]` over Int | `mpc`: additive shares over Z/2⁶⁴, Beaver triples, rounds and message schedule | simulated protocol reveals the function's (wrapping) result |
| `@[hls(T, A, units)]`, `@[hw]` over Int | `verilog`, `mealy`: list (or SAT) scheduled, left-edge bound datapath within T cycles and A units | RTL and Mealy machine simulated against the dataflow and the function |
| `@[cgra(target)]` | `cgra`: modulo schedule, placement and routes on a `std::hw.CgraTarget` | embedding of the DFG in the MRRG verified |
| `@[shader]` over Int (refined parameter ranges) | `spirv`: a SPIR-V 1.3 GLCompute kernel over 32-bit lanes, input buffer at binding 0 (invocation g's parameter i at g·P + i), results at binding 1; interval analysis proves every value fits 32 bits and no divisor is zero, so the kernel carries no trap checks | `spirv-val --target-env vulkan1.1` when installed, a structural check, and differential fuzzing against an interpreter of the emitted instructions |

The other domain artifacts are read from the typed values and the qubit dataflow of the std
domain modules:

| Source | Artifact | Validation |
|---|---|---|
| a function over `std::quantum` qubits (gates are `Quantum` operations, `1 Qubit` linear) | `qasm`: OpenQASM 3 with resets for allocated qubits and `if (c[b])` for classically controlled gates; `qnode`: QNodeOS-style per-unit programs of the TeleGate lowering; `magic`: magic-state factory plan; `surface`: surface-code patch layout | read back gate for gate; lowering proved by channel simulation or the gadget lemma; plan and layout recomputed from the circuit |
| `Neural.spiking` of a `std::snn` network | `snn-ir`: neurons with dynamics as data-flow graphs, synapses in compressed rows, inputs; `neuro`: per-core neurons and crossbars | read back and simulated: identical spike trains |
| `Analog.hybrid` of a `std::analog` model | `analog`: integrator gain, offset and 8-bit converter scale of each model whose tolerance the converter meets (a tighter one stays digital; with none, the error says why) | trajectory quantized within the configured error and the tolerance |
| a `std::nn` `Quantization` target with samples | `qnn-milp`: the robustness query of the quantized network around each sample as a MILP in CPLEX LP format (truncating divisions as bounded slack, unstable ReLUs big-M with a binary) | sections, named relational rows, and a bound for every variable checked |
| `CryptoProtocol.verify` of a `std::protocol` model | `proverif`: applied-π model with secrecy queries | declarations, arities and process structure checked |
| `P4.install` of a `std::p4` pipeline whose whole-switch theorem holds | `p4`: P4₁₆ for v1model: one 32-bit header per extracted field, other fields as metadata, exact-match tables with constant entries, registers counting to their limit, drops that a later forward does not undo, recirculation from egress within the bound | `p4test` when installed, otherwise structural: balanced blocks, every transition to a declared state, every table action declared, every applied table declared, one `main` |
| the `std::rt` task set of `RealTime` | `rt-schedule`: the hyperperiod table (`start end task` per slot) of deadline-monotonic or EDF-VD scheduling with LO budgets; `rt-evidence`: the analysis (response times or EDF-VD's x and virtual deadlines), its digest and the table's digest as JSON | every job of every task gets its LO budget between release and deadline, slots disjoint; evidence only when every timing obligation holds |
| the `std::edge` topology and services of `Edge` | `edge-placement`, `energy-placement`, `failover-plan`: `service node` lines (with tiers, energy, or standby and failover bound) | capacities, pins and deadlines re-checked on the placement, and on every standby placement with its primary's node failed |
| the `std::llm` schemas of `LLM` | `llm-grammar`: GBNF (llama.cpp) for the JSON objects of each schema | each schema satisfiable; the decoding mask accepts its witness and rejects it truncated; every grammar rule defined once and every reference defined |

## Profile-guided optimization (`profile.go`)

`hic --profile-generate` counts every block of the module as `Build` made it; the counters sit at
the arena base (R13, x26, s9, Wasm global 2) and every exit writes them to `hilang.profile` with the
module's shape digest. Counts precede target code generation, so every target writes the same
profile. `hic --profile-use=FILE` checks the digest, marks never-run blocks of executed functions
cold and blocks run at least 1/16 as often as the hottest one hot: cold blocks go off the hot path
and weigh 1 in the inlining plan against 4 for normal and 16 for hot call sites, and both weigh
spill costs.

## Matrices (`tensor.go`)

A `Matrix` is an arena block `[rows, cols, data…]` of Int elements, row-major, the value pointing at
the data. `matrix_new`, `matrix_get`, `matrix_set`, `matrix_rows` and `matrix_cols` lower like
arrays (shape and bounds checks exit 70). Each maximal tree of `matrix_add/sub/mul/transpose/scale`
is optimized during `Build` by a tensor e-graph saturated with the matrix-ring identities over
Z/2^64 (transposition of sums, scalings and products, associativity, both distributive laws,
scalar movement, commutativity of sums; to a fixpoint within 2^16 nodes), each applied rule a
`tensor-rule` claim. Classes carry symbolic shapes; extraction minimizes multiply-adds (r·k·c per
product, r·c per sum, fused transposes and scalings free, plus the root's materialization),
numerically when the shapes are compile-time constants and by polynomial degree otherwise. Only
products and the root are materialized; everything else is fused into the element loops. A root
read without transposition is written by one flat loop over its data, which the loop vectorizer
maps to SIMD; with a 64-bit lane multiply (every vector target: SIMD128 `i64x2.mul`, x86-64 from
`pmuludq`, NEON from 32-bit products as LLVM lowers `v2i64` multiply) a product is computed as dot products over rows of A and
of the packed Bᵀ (vectorized reductions over `mul x y`), otherwise with loop order i–k–j.
`matrix_get` of a tensor expression evaluates it at that element alone (a product becomes one dot
product, nothing is materialized; extraction then costs a product of inner dimension k as
k·(1 + cost(a) + cost(b)), so nested products cost multiplicatively), and a let-bound tensor expression used once inside another
tensor expression or `matrix_get` is fused into it.

## Code generation

- Register allocation (`regalloc.go`): liveness bit sets, interference graph, iterated register
  coalescing with per-node K from target clobber masks, biased coloring (move partners, ABI hints,
  two-address ties), spill slots as memory operands, constant rematerialization, spill-slot coloring.
  Opt 4 uses PBQP (`pbqp.go`: R0/RI/RII + RN, copy costs in edge matrices).
- Target register files: `regfile.go`; colors are hardware register numbers (FP registers from
  16 on x86-64, 32 on AArch64 and RISC-V). x86-64: the 13 GPRs other than rsp/r10/r11 (with BMI2
  a variable shift neither needs nor clobbers RCX). AArch64: x0–x7, x9–x15, x19–x28 (x8, x16, x17
  are encoder scratch; x18, x29, x30 never allocated). RISC-V: a0–a7, t3–t6, s0–s11 (t0–t2
  scratch). eBPF: r0–r3, r6–r9 (r4/r5 scratch; the kernel preserves a caller's r6–r9). Allocating
  modules reserve the arena pointer/limit (r15/r14, x28/x27, s11/s10) and instrumented ones the
  profile base (r13, x26, s9). The HILANG handler environment travels as an ordinary argument
  (evidence passing), so no register is reserved for it. Functions save only the callee-saved
  registers they write (AArch64 in stp/ldp pairs, d8–d15 with stp d).
- Instruction scheduling (`schedule.go`, opt ≥ 1, native targets): a list scheduler per block on
  the out-of-SSA program before allocation, by critical path under a per-target latency model,
  keeping data dependences (RAW/WAR/WAW), the order of effects, calls as barriers and a register
  pressure limit; translation-validated by value graphs (an unproved schedule is undone).
- `--emit=asm` (`listing.go`, `Listing`): the encoded bytes decoded back by the validation
  decoders — Intel syntax for x86-64, GNU syntax for AArch64 and RISC-V (ABI register names), the
  kernel's eBPF assembler syntax and WAT for Wasm — with function and block labels and branch
  targets and relocations named symbolically.
- Calling convention: arguments 0–5 in rdi, rsi, rdx, rcx, r8, r9 on x86-64, 0–7 in x0–x7 on
  AArch64 and a0–a7 on RISC-V; the rest are stored by the caller into an outgoing area at the bottom
  of its frame, so they sit just above the return address (x86-64) or the callee's frame
  (AArch64, RISC-V). Wasm functions take native parameters (one type per arity); eBPF calls take
  at most 5 arguments (r1–r5).
- x86-64 encoder (`encode.go`): immediate and LEA forms, fused CMP+Jcc, SETcc, CMOVcc, LEA
  shift-add fusion (registers tied by `tieShiftAdds` before allocation), sibling tail calls, red-zone leaf frames, saved callee-saved registers only,
  branch relaxation (rel8/rel32), 16-byte aligned loop heads with multi-byte NOPs.
- Self-contained code is linked by `internal/codegen/static.go` into a single-segment static PIE
  without interpreter; manifest notes stay unmapped. x86-64 images carry a GNU property
  note with the ISA level the CPU features need and the IBT/SHSTK claims the `ibt`/`shstk`
  features enable (Target CPU above).
  Other images are fixed-address `ET_EXEC` files with every address resolved at link time; no
  output needs a dynamic loader, GOT, PLT or load-time relocation.

## Testing

`fuzz_test.go` generates random terminating programs (including bit counting and and-not) and
checks the reference interpreter (`interp_test.go`) against every stage (optimized SSA, and-not
formation, out-of-SSA, native x86-64 execution) at opt 0, 1, 3 and 4, alternating the x86-64
baseline with the host's CPU features. The compiler's execution cases run natively for the
baseline and `native`, and under qemu for each architecture's baseline on a CPU model without the
extensions (cortex-a53; rv64 with Zba/Zbb/Zbs/Zicond off) and its full level on `max`.

## Objects, linking and debug information

`backend.Emit` returns a relocatable `Object` (`object.go`): the machine code, one `FuncMap`
per function, the constant pool and the relocations the encoders leave to the linker.
`internal/codegen` writes it as an ELF object (`--emit=obj`) or links it with `internal/link`
(`--emit=elf`).

- **Constants.** A string literal is the address of its copy in `.rodata` (`OpDataAddr`), laid
  out like an arena string (length word, bytes, NUL); equal literals share one copy. The address
  is PC-relative on every ISA: x86-64 `lea r, [rip+d]` (`R_X86_64_PC32`), AArch64
  `adrp`+`add` (`ADR_PREL_PG_HI21`, `ADD_ABS_LO12_NC`), RISC-V `auipc`+`addi`
  (`PCREL_HI20`, `PCREL_LO12_I`), Wasm a data segment at address 0 below the arena. eBPF
  programs have no constant pool.
- **Linking.** `internal/link` reads ELF64 objects, merges sections by name in input order,
  resolves global symbols (a duplicate or undefined one is an error), and lays out three
  segments (R: headers, `.rodata`, `.eh_frame_hdr`, `.eh_frame`; RX: `.text`; RW: `.data`,
  `.bss`) with no file padding between them. Linux executables are static PIEs (`ET_DYN`, no
  `PT_INTERP`/`PT_DYNAMIC`: every relocation is PC-relative). The build ID is the BLAKE2b-256
  of the program's manifest; with several objects the program's object, which defines
  `_start`, comes first and its manifest note is the first one.
- **Symbols.** `.symtab` names every function by its source declaration (`greet`, not the
  backend's worker `greet$body`), the entry `_start`, and every constant.
- **Separate compilation.** Whole-program compilation is the default: imported modules are
  linked into the program's CORE and optimized together (cross-module inlining and
  specialization, no forced arena). `hic --library --emit=obj` compiles a module to a library
  object whose first-order, value-typed functions are global symbols named `Module::name`;
  `hic --separate` compiles a program whose calls into imported modules are relocations
  (`R_X86_64_PLT32`, `R_AARCH64_CALL26`, `R_RISCV_CALL_PLT`), and with `--emit=elf` compiles
  and links its imports itself; `hic --emit=elf a.o b.o` links objects. Generic, higher-order
  and effectful functions are compiled into every object that uses them. Separately compiled
  objects all reserve the arena registers.
- **DWARF 5.** `.debug_info` has the compile unit, a subprogram per function (low/high pc,
  declaration line) and its parameters with location lists from the register allocator: the
  argument register until the prologue moves it, then every register or frame slot a forward
  must-dataflow over the allocated MIR proves holds it (its allocated location, the argument
  register while nothing overwrites it, and the copies moves make), each covering exactly the
  instructions it holds the value across, cut where an epilogue restores a saved register. `.debug_line` maps code to CORE spans; instructions keep
  their span through the optimizer's queries by value (`debug.go`). Every call the inliner
  splices in is a `DW_TAG_inlined_subroutine` (nested as the calls were, with `DW_AT_ranges` in
  `.debug_rnglists`, `DW_AT_entry_pc` and the call's file, line and column) of an abstract
  subprogram (`DW_AT_inline`) carrying the declaration's name, line and parameters. An inlined
  parameter is bound to the argument value: a constant argument is `DW_OP_constu …
  DW_OP_stack_value`; a register argument follows substitutions and is dropped when an
  optimizer query no longer defines it as before (a freed register number may be reused), and
  its location list is the allocated location wherever the value is live. Bindings are not uses:
  they keep no value alive and change no code. Source files are named
  relative to the compilation directory `.`: the compiled file by its base name, an imported
  module by its path under the module-path directory holding it (`a/b.hi` for `a::b`), so no
  build directory enters the artifact and a build is byte-identical wherever its sources are. The language is recorded as
  C11 so debuggers evaluate HILANG's word values with C syntax. x86-64, AArch64 and RISC-V code
  has line tables, parameter locations and `.eh_frame` with the CFA rule at every prologue and
  epilogue instruction (and `.eh_frame_hdr`; AArch64's d8–d15 use `DW_CFA_offset_extended`); the
  entry's return address is undefined, ending backtraces.
- **Freestanding.** `-none-elf` executables are `ET_EXEC` at the board's load address
  (x86-64 0x100000, AArch64 0x40080000, RISC-V 0x80200000) and link the startup object of
  `codegen/runtime.go` first: `_start` sets the stack pointer, clears `.bss`, copies `.data`,
  calls `hi_main` and halts (`hi_halt`: QEMU isa-debug-exit on x86-64, PSCI `SYSTEM_OFF` on
  AArch64, SBI System Reset on RISC-V); `hi_write` is the console (COM1, PL011, SBI DBCN).
  The program's code uses only those: exits and traps pass their code to `hi_halt`, writes call
  `hi_write`, the arena is `[__hi_arena_start, __hi_arena_end)`, the argument block is a zero
  word (no command line), no stack guard is installed, and reading or opening files and threads
  are compile-time errors — the image's only system-call instructions are the startup object's
  SBI `ecall`s on RISC-V (`freestanding.go`).
  `--image=bin` is the memory image from the lowest loaded address, `--image=hex` Intel HEX.
- **LLVM.** `--emit=llvm` translates the optimized SSA MIR (`backend.Lower`) into LLVM IR with
  the custom backend's semantics: checked arithmetic and divisions trap with the C2 codes, the
  arena is reserved with `mmap`, system calls are inline assembly and `_start` reads argc/argv.
  `--backend=llvm` compiles it with `llc` and links it with `ld.lld`; without them the build
  fails with an error naming the missing tool. Threads, vector programs and profiling use the
  custom backend.
