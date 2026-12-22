# Native backend (`crates/hi-mir`, `crates/hi-encode`, `crates/hi-codegen`)

The native backend (`crates/hi-mir`, `crates/hi-encode`, `crates/hi-codegen`) compiles CORE to machine code. The compiler generates code from the pass
registry's output module: the CORE passes (frontend checks and the mid-end below) run there through
`crates/hi-domains/src/registry.rs` and `crates/hi-core/src/midend.rs`; passes implemented in the backend decline on CORE ("runs in the native backend")
and are certified after emission from the counters of the backend `Report`. `build` (`crates/hi-mir/src/build.rs`) first
monomorphizes, then compiles closures and effect handlers away (`hi_core::lower_effects`, below): the
code it lowers is first order and performs no handled operation. An operation the entry performs
that no handler handles is an error (`E.UNHANDLED`, reported by the compiler before emission);
session operations on endpoints and the built-in `throw` are the only operations left, and the
backend lowers them natively.

```
registry (hi-domains) → monomorphize → lower_effects (defunctionalize, evidence translation)
→ build (SSA with phis) → expand_bit_counts → optimize (opt ≥ 1) → contract checks → form_and_not
→ sink_phi_updates → destroy_ssa → layout_blocks → allocate → size budgets → validate_module → encode (hi-encode)
→ codegen static ELF (hi-codegen)
```

## Target CPU (`crates/hi-mir/src/cpu.rs`)

A build is for one exact machine: the triple and the CPU's instruction-set extensions
(`docs/spec/implementation.md` A14). `hic --target-cpu=SPEC` names the CPU: `native` (the default), a level
(`x86-64`, `x86-64-v2`, `x86-64-v3`; `armv8-a`, `armv8.1-a`, `armv8.9-a`; `rv64gc`, `rva22u64`,
`rva23u64`), or either followed by `,+feature` / `,-feature`. `native` reads `/proc/cpuinfo` and
keeps the features every core has; it exists only when the target is the host (Linux, same
architecture), so a cross or freestanding build names its CPU, and an omitted `--target` is the
host's triple. Wasm and eBPF triples take no CPU: the triple fixes their features
(`backend.FixedFeatures`; `wasm32-wasi-threads` has `threads`). The resolved feature list (`backend.Features`)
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
| RISC-V `v` (RVV 1.0; in `rva23u64`) | vector-length-agnostic vector loops (`vsetvli` strip mining, LMUL 4, no scalar epilogue), `vfredosum` ordered sums | scalar loops |
| x86-64 `ibt` | `endbr64` at every indirect-branch target (the stack-overflow signal handler, exported functions); property claims IBT | no landing pads, no claim |
| x86-64 `shstk` | property claims shadow-stack compatibility (every return matches its call) | no claim |
| Wasm `threads` (the `wasm32-wasi-threads` triple) | wasi-threads: imported shared memory, `thread-spawn`, `memory.atomic.wait64`/`notify` (Threads and atomics, below) | `spawn` runs the function to completion |

`clz`, `bic` (and-not) are base AArch64; Wasm has `i64.popcnt/clz/ctz`; eBPF uses the
expansions. On x86-64 the ELF also records the micro-architecture level the features need
(`GNU_PROPERTY_X86_ISA_1_NEEDED`; `ibt` and `shstk` do not raise it) and, in
`GNU_PROPERTY_X86_FEATURE_1_AND`, exactly the control-flow enforcement the CPU enables: IBT with
`ibt`, SHSTK with `shstk`, neither (no such property) otherwise; `--emit llvm` names them in
`target-features`.

## Closures (`crates/hi-core/src/lowering.rs`)

Whole-program Reynolds defunctionalization: every lambda and every top-level function used as a
value becomes a constructor of the generated data type `Fn%` (fields: captured locals), and every
application whose head is not a known top-level function becomes `apply%k f a1 … ak`, a generated
function matching on the constructor. Under-application builds a partial-application constructor;
over-application applies the result to the remaining arguments. Closures are ordinary boxed data
and, within one object, every call is direct; a lambda reaching `build` is an error.

The closure ABI (`crates/hi-core/src/closureabi.rs`, `crates/hi-mir/src/cabi.rs`; choices.md C22) is the one place
code addresses exist. A closure crossing to another object (separate compilation) or to C is two
words: the address of `closure%entry%k` (`OpFuncAddr`, which makes it address-taken: `endbr64`
under IBT) and the closure as its environment; `build` splits each closure argument of an
`extern` call that way (`closureABIArgs`) and compiles the entries it needs. A function exported
with closure parameters is a wrapper taking the two words, building an imported-closure
constructor and calling `name%ho`; `apply%k` on that constructor is `call%indirect code args…
env`, lowered to `OpCallIndirect` whose Target is its signature (every word an int) and the
closure type's declared row: the call's mod/ref summary (memssa, no_alloc, constant-time). An
indirect callee may always allocate. The allocator keeps the code address out of the call's
argument registers. Encodings: x86-64 `lea`/`call r/m64`, AArch64 `adrp`+`add` (relocations
against the function's symbol)/`blr`, RISC-V `auipc`+`addi`/`jalr`, Wasm a funcref table slot
(`OpFuncAddr` resolves to the constant, like a constant's address) and `call_indirect`, LLVM
`ptrtoint`/an indirect `call`; eBPF rejects both (`CapIndirectCalls`). Each FuncMap records its
indirect calls' signatures (`Indirect`) and function addresses (`Funcs`), which the lifters read
back as `OpCallIndirect`/`OpFuncAddr`; cf-protect admits only recorded indirect calls.

Device accesses (`OpMMIORead`, `OpMMIOWrite`, and `OpFence` with Target `io`; `crates/hi-kernel/src/ast.rs`,
`crates/hi-kernel/src/typecheck.rs`, choices.md C20) exist only on freestanding targets. Every analysis keeps them in program order
with each other, fences and calls, never removes one, and treats each as possibly writing any
memory. Each is one load, store or fence the FuncMap marks (`MMIO`): on x86-64 the same
instruction as an ordinary access (`mov r, [r10]`, `mfence`), which the lifters read as the device
operation where marked; a wrong mark only fails the proof.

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

## Effect handlers (`crates/hi-core/src/evidence.rs`)

`hi_core::lower_effects` is generalized evidence passing (Xie and Leijen, ICFP 2021) as a CORE→CORE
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

## CORE mid-end (`crates/hi-core/src/midend.rs`)

`hi_core::run_midend_pass` runs every pass in document order; the registry (`crates/hi-domains/src/registry.rs`) runs each one alone. Fact-driven rewrites after the kernel admits the module. Facts are path conditions, lengths of
let-bound arrays and, inside a specialized clone only, a `requires` precondition; every decision is
an arithmetic certificate the kernel's prover replays.

| Pass | Rewrite |
|---|---|
| bce | `array_get`/`array_set` with a proved `0 ≤ i < len(a)` use the unchecked primitives |
| inplace-update | `array_set` on a unique array (fresh, or held by a linear binding no other reference reaches: `crates/hi-kernel/src/qtt.rs`) updates in place; a match on a unique local whose arm returns a constructor of the scrutinee's type with no more fields marks both (`CellReuse`), and the backend builds that value in the matched cell; the kernel re-checks each one |
| lifetime-place | a unique linear array's single read releases it (`array_get%last`) |
| proof-rewrite | dominating reads are reused; identity casts erased |
| smt-peephole | branches and comparisons decided by the facts are folded |
| contract-specialize / pre-minversion | `f$spec` optimized under `requires`; proved call sites call it, the rest are guarded. The precondition is instantiated with the arguments it names: a closure argument it does not name is irrelevant, an array argument enters through its length (`len(array_set d i v) = len(d)`, `len(array_new n x) = n`), so a self-recursive loop's own call proves it and the loop stays in its clone |
| effect-fuse | `@[state]` effects: get after put is the put value, overwritten puts disappear |
| atom-linearize | atomic sections over unique arrays are marked fence-free |
| cap-strip | unread capability parameters and implicit type parameters are erased with their arguments; `revoke` and `revise` (which act on capabilities, which have no runtime value) become `()`, and `consume(x)` becomes `x` |

## Memory, data and I/O

- Arrays (`array_new/len/get/set`) and strings live in a bump arena (R14/R15 on x86-64, x27/x28 on
  AArch64, s10/s11 on RISC-V, two globals on Wasm). Natively it is one anonymous mapping reserved
  at startup with `MAP_NORESERVE` (64 GiB, halved while the kernel refuses, down to 4 MiB): pages
  are committed on first touch, so the arena grows with no code on the allocation path. Wasm starts
  with 4 MiB and `memory.grow`s by the missing pages or its current size, whichever is larger; on
  wasi-threads each thread's arena is a chunk of the shared memory that grows by at least 4 MiB and
  moves to the new pages when another thread grew the memory since (a reset to a mark below the
  chunk is refused).
  Freestanding images have a fixed arena in `.bss` sized by the program (choices.md C6:
  `--arena`, else the entry's proved allocation bound, else 64 MiB). Allocation checks capacity without overflow (exit 71); out-of-bounds accesses
  exit 70. `region r where e` takes a
  heap mark and resets it at exit (region-arena). A result that may hold arena memory is evacuated
  instead (`crates/hi-mir/src/evacuate.rs`): the call `hi%region%K (v, mark)`, K the key of the result's layout, is the
  region's exit. It allocates a zeroed forwarding bitmap (a bit per word of the region) and a result
  slot at the arena top, copies what v reaches inside the region with the type-directed copiers
  `hi%evac%K (v, slot, lo, bitmap, delta)` (a copied block's first word becomes its copy's final
  address and its bit is set, so shared objects are copied once; a block's last field of its own
  layout — a list's tail — is copied by the copier's loop, not a call), slides the copies down to
  the mark and resets the arena past them. Each has a reference form generated from the layout
  (`crates/hi-mir/src/reference.rs`); `verify_regions` and the reclamation checks treat the call as the
  region's exit and its result as memory outside the region; the inliner never inlines it. On
  wasi-threads a region whose result holds arena memory takes no mark and keeps its memory: its
  arena may have moved to another chunk, below which the slide to the mark could run. A
  closure is copied as the constructor of the defunctionalized data type `Fn%` it is: each field is
  typed by the value it captured (`hi_core::defunctionalize`), so the copier follows the captured
  lists, strings and closures. A result that holds a channel endpoint or a `Shared` array (or a
  closure that captured a value whose type is not known: another object's closure) keeps the
  region's memory: those objects are shared with other threads — a spawned task or the peer
  endpoint holds the same address and reads it concurrently — so moving them, or reclaiming the
  block they occupied, would leave the other thread with a stale address. A unique
  linear array released at the arena top is popped (lifetime-place), and a constructor marked for
  cell reuse (core `CellReuse`, placed by inplace-update) is stored into the matched cell (`crates/hi-mir/src/build.rs`). The arena has no per-size free lists: an allocation is one bump on every target,
  which the evacuation's slide of contiguous copies and the regions' mark discipline rely on; data
  cells are never released one by one (cell reuse recycles them in place, with no bookkeeping), and
  arrays released below the top return with their region. eBPF rejects allocating programs,
  and, before encoding, every call graph the Linux verifier rejects (`crates/hi-mir/src/postopt.rs`): recursion,
  chains of more than 8 frames, and chains whose frames (spill slots plus helper scratch words,
  each frame rounded up to 32 bytes) exceed 512 bytes. eBPF programs are described in their own
  section below.
- Data values are words (`crates/hi-mir/src/build.rs`): enums are tags, single-field types their field, `@[repr(sentinel, n)]`
  options use n for the empty case, `@[repr(packed, b)]` packs tag and proved-range fields, all
  else are arena blocks with a tag word only for multi-constructor types. Pairs and binary sums
  are built-in data of that kind: a pair is a block of its two components, `inl`/`inr` a block of
  its tag (0, 1) and its payload, so both pass to and return from calls, nest (a triple is a pair
  of a pair), and match like constructors (`(a, b)`, `inl p`, `inr p` patterns, nested). A pair
  whose first component is an erased witness (`(0 n : Nat) ** Vect n Int`) is its second
  component after monomorphization.
- Strings are UTF-8 bytes: a length word, then the bytes packed eight to a word and NUL-terminated
  (`crates/hi-mir/src/build.rs`); a string value points at its first byte. `string_len/byte/concat/slice/eq` and
  `print_string` work on bytes.
- System calls are one op, `OpSys` (`crates/hi-mir/src/io_runtime.rs`): `write`, `read`, `open` (openat with `AT_FDCWD`,
  read-only), `create`, `append`, `opendir`, `close`, `unlink`, `rmdir`, `mkdir`, `rename`,
  `statx`, `getdents`, `poll`, `clock_gettime`, `nanosleep`, `mbind` and the futex wait and wake
  map to Linux numbers per target, and to their WASI preview1 counterparts (`fd_write`,
  `fd_read`, `path_open` against the first preopened directory, `fd_close`,
  `path_filestat_get`, `fd_readdir`, `clock_time_get`, `poll_oneoff`, `environ_get`, …). WASI preview1
  passes 32-bit pointers into the memory exported as `memory`: a wasm32 module's own memory (iovecs
  and result words at the arena pointer, or after the constants without an arena); on wasm64 a
  second, 32-bit memory (the WASI window, memory 1; the program's 64-bit memory is exported as
  `heap`). A wasm64 call copies its buffer or path into the window with `memory.copy` (and a read's
  bytes back on success), growing the window to fit (exit 71 if refused); one call moves at most
  1 GiB, a larger request being a short read or write. Wasm modules are WASI commands
  exporting `_start`. A failed call returns a negative value, which std::os turns into an
  `IoError` (choices.md C18).
- The entry ABI and standard I/O follow `docs/spec/choices.md` C18 (`crates/hi-mir/src/io_runtime.rs`). `OpArgv` is the
  argument block: the initial stack pointer natively, and WASI `args_get` on Wasm. Int/Nat
  parameters are parsed in IR. std::io's native `Io` effect and `print_string`/`print_int` write
  standard output through a static `.bss` buffer, flushed at program exits. Where threads run
  (Linux, wasi-threads) one futex mutex, the word `hi%outlock` (0 free, 1 held, 2 held with
  waiters; Drepper's mutex with compare-and-swap), guards the buffer and the formatting scratch:
  `hi%out`, `hi%flush`, `hi%writeInt`, `hi%writeChar` and `hi%put` hold it for the whole operation,
  so each write's bytes reach their descriptor together. Taking a free lock is one compare-and-swap,
  releasing an uncontended one one decrement; a contended taker sleeps in `futex` wait
  (`memory.atomic.wait64` on wasi-threads) and a release that finds waiters wakes one. Freestanding
  programs have one thread and no lock.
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
before allocation (`crates/hi-mir/src/postopt.rs`: `(b<0) ≠ (a+b<a)`, constant-operand bounds, `mulh` on RISC-V,
an exact quotient test elsewhere). The range analysis (`crates/hi-mir/src/ranges.rs`) proves checks redundant and
makes them wrapping; the vectorizer and the tail-recursion accumulator only take wrapping
operations; a call is deletable when unused only if its callee is pure and cannot exit
(`removable_calls`).

The entry installs a SIGSEGV/SIGBUS handler on a 64 KiB alternate signal stack (`mmap`,
`sigaltstack`, `rt_sigaction` with SA_ONSTACK, raw system calls) that exits with 75 on x86-64,
AArch64 and RISC-V (`crates/hi-mir/src/io_runtime.rs`): Linux keeps a guard gap below the main stack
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

## IR (`crates/hi-mir/src/types.rs`)

- Values: `NoValue` (zero), `VReg`, `Immediate`, `StackSlot`. 64-bit two's-complement words.
- Ops: Mov Add Sub Mul MulHi UMulHi Div Mod And Or Xor Shl Sar SetEq..SetGe Select Call ParseArgv LoadParam Phi,
  Popcnt Clz Ctz (the `popcount`/`clz`/`ctz` builtins; clz and ctz of 0 are 64) and AndNot (formed
  only for targets with an and-not instruction).
  `Call` takes any number of arguments in `Args` (`for_each_use` visits them, so every pass sees them).
  FAdd FSub FMul FDiv FSqrt FEq FNe FLt FLe IntToFloat FloatToInt are IEEE-754 binary64 operations on
  bit patterns held in ordinary registers (see Floats).
  AddChecked/SubChecked/MulChecked exit 74 on overflow; Div/Mod operands never divide by zero or
  MinInt by −1 (Build guards them); shifts use count mod 64; Sar is arithmetic; compares are signed.
  `Select` is `(A Cmp B) ? C : D`. `MulHi`/`UMulHi` (the `mulhi`/`umulhi` builtins: high word of
  the signed/unsigned 128-bit product) are one instruction on targets in `target_has_mul_hi`;
  `expand_mul_high` (`crates/hi-mir/src/postopt.rs`) rewrites them into four 32-bit products on Wasm and eBPF.
  A `match` of an Int against at least four literal keys whose arms are all constant words, with a
  default arm and keys filling at least 2/5 of their range, is a range test and one load from a
  constant-pool word table (`crates/hi-mir/src/build.rs`; not on eBPF, which has no constant pool).
  RegionEnter/RegionExit/FreeTop (MIR only) make regions and linear last-use release explicit;
  `expand_regions` (`crates/hi-mir/src/postopt.rs`) lowers them to arena operations before SSA destruction.
  Every opcode's operand shape is checked in `crates/hi-mir/src/ops.rs`.
- Terminators only in `Block.term`: Return, Exit, Branch, If (`Cmp` on A, B; `CondNZ` tests A ≠ 0).
  `build` branches on a comparison's operands (`if.le n k`) when the condition is the comparison it
  just computed, so loop tests are compare-and-branch from the start, not a materialized flag.
- SSA invariants hold from build until `destroy_ssa` (`crates/hi-mir/src/ssa.rs`): one definition per register,
  phis at block heads keyed by predecessor label, no parallel edges.

IR layers: MIR is `Function` in SSA form. `Function::display` / `parse_function` (`crates/hi-mir/src/text.rs`)
are its lossless canonical text and parser, and `hash()` its content address. MIR is checked
after build, after every optimization round, after inlining, after superoptimization and before SSA
destruction by `verify_ssa` (`crates/hi-mir/src/ssa.rs`: operand and terminator shapes, parameter indices and
loads at the entry head, SSA dominance, fact indices; linear after one dominator analysis),
`verify_calls` (targets and arity), `verify_types` (`crates/hi-mir/src/ssa.rs`: the inferred int/ptr/f64/word lattice
admits no pointer used as a float, float used as an address or non-pointer region token) and
`verify_regions` (`crates/hi-mir/src/postopt.rs`: no value allocated in a region, or released by `FreeTop`, is used
after the release, and no region value escapes through a store). LIR is the same type after
`destroy_ssa` and `allocate`, without effect rows, checked by `validate_module` (`crates/hi-mir/src/validate.rs`):
operand shapes, call arity, reachability, definite assignment of registers across clobbers and
register typing (`check_lir_types`, TAL-style block preconditions whose text is hashed into the
validation hash). `crates/hi-mir/src/interp.rs` is the reference interpreter all validation runs on; it runs each
function as code compiled for the run (registers and slots numbered into a frame
reused per call depth, phi arguments resolved per edge, callees and constants resolved, each
instruction classified once), with exactly the semantics and diagnostics of the IR.

## Optimization pipeline (`crates/hi-mir/src/pipeline.rs`)

**Policy: the binary over the compiler.** Compile time is spent freely for a better binary. No
optimization or feature is left out, gated off by default or cut short because its gain is
small or its cost in compile time is large: the default level is `--opt=4` (everything,
including superoptimization and PBQP allocation), e-graphs and tensor e-graphs saturate to a
fixpoint, memory forwarding walks whole definition chains, the inlining plan is solved to proven
optimality, superoptimization covers every block, and every pass of every function is
proved. The remaining limits are memory bounds on graph sizes, termination bounds on rewrite
rounds, and cost models that weigh binary size and speed (unrolling, if-conversion, inlining
growth) — none trades binary quality for compile time.

Bottom-up over call-graph SCC waves (Tarjan + Rayon wave-parallel compilation). Each function's pipeline is the persistent `Optimize`
query of the backend's query spine (`crates/hi-mir/src/spine.rs`): keyed by the function's canonical text and its
context (target, CPU, level, laws, and per callee its text hash, purity, mod/ref summary and call
class), stored with its report delta and validation records in the compile's content-addressed store
(`hic --cache-dir`). Within it the aegraph runs as the `EGraph`, `Saturate` and `Extract` queries and
the CFG rewrites as the `CFGEquality` query. Per function, to a fixpoint:

| Pass | File | Algorithm |
|---|---|---|
| CFGEquality | `crates/hi-mir/src/spine.rs`, `cfg.rs` | simplifyCFG, if-conversion and tail recursion to their own fixpoint, then block-level equality saturation (cfg-egraph): e-classes are continuations, e-nodes block shapes; congruence closure merges bisimilar blocks (empty-jump bypass, if with congruent successors → jump, cross-jumping of identical block-local tails within one loop), and return/exit blocks of ≤ 4 instructions are duplicated into jumping predecessors when the loop-weighted jump costs more than the copy |
| simplifyCFG | `crates/hi-mir/src/cfg.rs` | branch folding, block merging, empty-block bypass, return duplication, jump threading |
| if-conversion (branch-shape) | `crates/hi-mir/src/cfg.rs` | diamonds/triangles/return pairs with ≤ 4 cost → `Select` (CMOV), including two latches carrying different next values into their loop's header (collatz's `n & 1 ? 3n+1 : n >> 1`) |
| tail recursion | `crates/hi-mir/src/cfg.rs` | loops with parameter phis; accumulator recursion for add/mul/and/or/xor |
| SCCP | `crates/hi-mir/src/sccp.rs` | Wegman–Zadeck |
| ranges | `crates/hi-mir/src/ranges.rs` | interval analysis over SSA with widening/narrowing, refined by dominating branch conditions: checked ops proved in range become wrapping, decided branches and comparisons fold |
| aegraph | `crates/hi-mir/src/aegraph.rs` | hash-consed e-graph saturated by its rewrite rules (folding, identities, reassociation, strength reduction, signed magic division, user laws) with egg-style deferred rebuilding, to a fixpoint (bounded only by `egNodeBudget`, 2^20 nodes; proof unfolding to depth 16); every rule instance enters only when proved over both sides by `hi_bv::equivalent` (ring normal form, complete for commutative-ring identities, then a BDD) or, for constant division, when its magic triple satisfies the Granlund–Montgomery bound (`hi_bv::magic_valid`) and the emitted quotient is the Granlund–Montgomery template (`hi_bv::division_matches`); user laws are recorded as `ring` claims; every union carries a proof-forest edge (rule claims, congruence or constant folding, after Flatt et al., FMCAD 2022) and the Extract query certifies only what the extracted code relies on: the explanation of each original node against its extracted member, constant folds as `fold` claims; a function's e-graph is merged, proof forest included, into one global saturated e-graph per laws and target shared by every function, module and build (kept in the query store, compacted beyond `egBaseBudget` (2^17) nodes to half the budget — the classes the last function used plus the newest rest — so compaction runs at most once per `egBaseBudget/2` new nodes; the decoded base is memoized in process by content hash and each function merges into a clone), and extraction is demand-driven from the function's own classes, so earlier rewrites are reused across functions, edits and compilations — output may therefore depend on the cache's history, and `hic --repro` compiles without a persistent cache; Knuth extraction on critical-path latency, Click GCM placement guarded by down-safety, with lazy-code-motion style phi merges at joins (GVN, LICM, PRE without speculating multi-cycle operations), compare/branch and compare/select fusion, pure-call CSE |
| induction variables | `crates/hi-mir/src/loops.rs` | chains of recurrences; closed-form exit values; dead loop deletion |
| full unrolling (unroll-by-grade), unroll-twice | `crates/hi-mir/src/loops.rs` | LCSSA + peeling of loops with constant trip count ≤ 8; an innermost loop of pure arithmetic with ≤ 16 instructions otherwise gets a second copy of its body inside the loop (the exit test kept between the copies), so values rotating through its phis need no back-edge copies |
| DCE | `crates/hi-mir/src/dce.rs` | mark-sweep over SSA, calls to pure callees that cannot exit deletable |
| redundant calls | `crates/hi-mir/src/effects.rs` | dominator-scoped value numbering of deterministic calls (effects only exn/throw/raise/div, no memory reads, writes or allocation) |
| vectorize / simd-synth | `crates/hi-mir/src/loops.rs` | canonical array loops (fills, copies, maps, add/xor/or/and reductions and ordered binary64 folds) split into a SIMD body over the target CPU's lane count (4 with AVX2, else 2) and the scalar loop as epilogue, run every round so loops made by tail recursion qualify; on RISC-V with `v` one vector-length-agnostic RVV loop (`vsetvli` asks for the elements left) runs every element and the scalar loop none. Lanes are 64-bit words, integers or binary64 (`fadd`, `fsub`, `fmul`, `fdiv`, `fsqrt`: the scalar IEEE operation per lane in the scalar operand order, so a float map is bit-exact). Lane programs: the scalar body's own chain of lane operations, unless an enumerated integer program (proved by ring normal form or BDD; up to four operands) is cheaper; float programs are never synthesized. Loop invariants — registers or constants, any mix of integer and binary64 — are broadcast once before the loop: the first in C (lane operand `c`) when no second source takes it, the others in the instruction's Args (`c1`…), up to seven (XMM8–XMM15 on x86-64, v18–v25 staged as d18–d25 on AArch64, Wasm locals; three on RVV: v16, and v0 and v28 staged through ft0/ft1), so `x·3.0 + 1.0` is `fmul x c; fadd t0 c1`. A float accumulator is never reassociated (no law makes IEEE addition associative): `fold-fadd`/`fold-fsub`/`fold-fmul` compute the lanes a vector at a time and fold them into the accumulator one by one in element order from the loop's own initial value (`vfredosum` on RVV, which has no ordered product: RVV folds only sums). The 64-bit lane multiply is `i64x2.mul` on SIMD128, `vmul.vv` on RVV and a `pmuludq` sequence on x86-64 or 32-bit products on NEON. A reduction or fold reads its sources at any affine index `s·k + o` with `o` a loop-invariant register (a constant offset stays scalar: the provers do not yet relate it): the vector instruction reads from `base + 8·o`, computed before the loop, and an integer reduction on x86-64 with AVX2 also with a stride `s ≠ 1` (`reduce-add@1,64`: lane `j` of the second source is `C[64·j]`), its lanes gathered by `vpgatherqq` — matmul's column of B |
| memory forwarding, scalar replacement | `crates/hi-mir/src/memssa.rs` | Memory SSA over the whole function: loads walk their memory state's definition chain to a store of the same word (forwarding) or a dominating load (reuse), through phis whose inputs agree; alias-eliminate from origin sets (allocation sites, parameters, unknown) with escape analysis and byte ranges, modref-precise from module-wide mod/ref summaries (written parameters, indirect writes, captures). Then scalar replacement of aggregates: constant-size blocks are grouped with the copies and phis (joins and loop headers) that carry their address, and a group escapes when an address is used other than as the base of a word access at a constant index inside every block of the group (call, store as a value, return, comparison, offset, phi with an outside operand). A group that does not escape and whose blocks are written only where they are allocated has its loads replaced by the stored fields (through a phi of pointers, a phi of fields; at a loop header, fields carried around the loop), so matches on known tags fold; one with no load left loses its stores and allocations |

A `bdd` proof (`bv.ProveEqual`, which the certificate checker runs too) first abstracts, on each
side, every outermost operation that also occurs in the other side to a fresh variable
(structurally equal subterms to the same one): rewrites mostly relate their sides through shared
operands (`x − y = 0 ⇔ x = y`), whose own BDDs — magic-division quotients, products by dense
constants — can exceed the node budget although the identity over them is tiny. An identity
proved for every value of those variables is a substitution instance away from the claim. Failing
that, it abstracts the products whose BDDs grow exponentially with the word size — every outermost
product of two non-constant words and every high product (`mulhi`, `umulhi`) — to fresh
variables, structurally equal products to the same one. When that abstract proof fails, 32 of its
counterexamples are evaluated on the original sides; a difference refutes the claim at once, and
only when none differs is the claim decided by the BDD of the products themselves. Every
operator's BDD encoding is tested against `bv.Eval` exhaustively over small words and on random
64-bit ones.

An e-graph extraction is certified by explaining every original node of the classes the code
reads against the chosen member — including the conditions it reads only through a fused
comparison (a branch or select on a chosen comparison), whose original comparison may have been
rewritten.

Translation validation (`crates/hi-mir/src/validate.rs`, `crates/hi-mir/src/stripmine.rs`, `crates/hi-vg`): every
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
that differ by d are distinct words only when 8·d ≠ 0 mod 2⁶⁴. Words of distinct blocks are
distinct — two allocations, or an allocation and a parameter's block (memory safety: an access
stays within the live block its address derives from) — and a load reads past an allocation of
another block. A fresh block is sealed when its address (through value gammas, mus and etas of
addresses) only ever serves as the base of word loads and stores; a load of a sealed block reads
past every other effect (calls, system calls, atomics), which cannot reach it. A load through a value gamma of bases is the gamma of the loads, each reading the
arm of a world gamma on the same condition, so a load through a phi of pointers is forwarded on
each path; a load at a constant index through a mu of bases, in a world mu of the same depth, is
the mu of the loads of the initial and the next world and base (every mu of depth d at a point
reads the same iteration), so a block carried around a loop is forwarded on each edge.

When the two roots are not proved equal, the allocations nothing observes are erased
(`crates/hi-vg/src/erase.rs`) and the proof runs once more without them. A class is free when a
member computes it without the pointer of an erased allocation, well-founded except through a
mu's next operand (νX. μY.), with the world after an erased allocation or a store into its
block free when the world before is. When both roots are free, the graph of the free nodes,
each erased world after merged into the world before, replaces the graph: worlds then compare
modulo the erased blocks, which no free node reads, and the nodes that could (unforwarded loads
of the block, calls passed its address) are dropped rather than kept to derive equalities from
the merged worlds. Only constant-size allocations are erased, and an allocation a root needs —
returned, passed to a call, stored outside erased blocks, chosen by a needed gamma, read by an
unforwarded load — is kept while the others are tried again. Allocation addresses being
unspecified and arena exhaustion no obligation of an unobservable allocation
(`docs/spec/choices.md` C2), the erased program's outcome is the original's.

It applies gamma rules (`crates/hi-vg/src/gamma.rs`, `crates/hi-vg/src/choice.rs`):

- A negated, conjoined or disjoined 0/1 condition is decomposed into nested gammas.
- A gamma inside an arm on the arm's own condition is decided.
- When the rules saturate without a proof, a last retry orders nested gammas by atom, as
  decision diagrams do: `gamma(c, t, f)` whose arms hold a gamma on a lesser atom `d` becomes
  `gamma(d, gamma(c, t|d, f|d), gamma(c, t|¬d, f|¬d))`, each arm taken where `d` decides it.
  Choices two programs nest in different orders meet. The trees can grow exponentially, so the
  first attempts run without it.
- A choice between two applications of one operation becomes the operation of the choices. This
  covers calls and effects, whose world operands are chosen by a world gamma.
- Choice pairs `R ∧ c ↦ a`, `R ∧ ¬c ↦ b` join into `R ↦ gamma(c, a, b)`, and split back
  (normalized again). With `a = b` they join into `R ↦ a`. This proves if-conversion of exits.

Only the first choice member of each class, and the choices of the graph itself, are rewritten.
Re-deriving variants of variants built new conditions every round and never reached a fixpoint.
Rule-built nodes name their operands by class, so re-deriving a node finds it again. Loop rules
(`crates/hi-vg/src/loops.rs`):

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
Vectorization is proved by strip mining (`crates/hi-mir/src/stripmine.rs`): the vectorized function with each
`OpVector` replaced by its reference loop (`expandVectors`: lanes `j <u D`, the lane program per
element, a strided source read at `s·j`, a reduction folded from its identity) is compared with the original whose loop first runs
a copy that also leaves when `k ≥u D` and then continues in the loop itself (`stripMine`; `while c:
F` is `while c ∧ c′: F; while c: F` for any `c′`). The vector count is `n & −L` for `n ≥ 0` and 0
otherwise (`vectorCount`), so the copy's exit test reduces to `k ≥u D` by the bounded-index rule.
Layout is
proved by a `block-order` claim: the after function is the before function's blocks, by label and
text, permuted with the entry block first (MIR control flow names its targets, so only the
entry's position carries meaning). Before the value-graph search, a change whose pass recorded a
witness (`crates/hi-mir/src/stripmine.rs`, after Namjoshi and Zuck's witnessing transformations) is checked locally:
the pass records the correspondence it made (`Function.witness`: substitutions, blocks it copied
with their register maps — the unroller's peeled iterations — and, for inlining, the calls it
expanded with the names it gave them, which a reference expansion `spliceCall` replays on the
before side), and `buildSimWitness` turns it into synchronization points (every loop header of
after, blocks paired with a loop header of before, joins many paths reach), a register relation
at each, and candidate memory facts (a word a replaced load read holds its value), pruned to the
inductive ones Houdini-style (`refineFacts`). `checkSimulation` runs every path of after from a
point to the next point or an exit symbolically over symbols for the related registers and a
world holding the point's facts, runs before alongside (branches decided by the path's facts,
or by `vg.Prove` against an assumed condition, otherwise split on both outcomes, infeasible
combinations dropped), and proves the relation, the facts, or the outcome at each end, one
loop-free obligation at a time. A wrong witness only fails an obligation; the change then falls
back to the search. The claim is `witness-simulation`, its payload the two texts (bound to the
claim's digests), the expanded callees, the call summaries and the witness. Proofs are memoized process-wide by the pair of canonical
text hashes (`proofMemo`, cleared past 256 MB of payloads): every prover is a deterministic
function of the two texts, so another optimization level or module meeting the same change reuses
the proof. A change no prover proves is also run in the interpreter on 16 argument vectors
(before and after, each calling itself); a difference is a "changed behaviour" error, while
finding none leaves the change unproved. Register allocation is validated by Rideau and Leroy's equation dataflow
(`crates/hi-mir/src/regalloc.rs`), aligned exactly by the allocator's witness of the moves it deleted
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
is validated against the reference lowering (`crates/hi-mir/src/reference.rs`): a direct syntax-directed
translation of the first-order CORE the builder accepts, one fixed MIR shape per construct — no
constant or condition folding, no lookup tables, no fused compare-and-branch, the division guard
always emitted, a phi at every join. It shares with the builder only what defines the operations
(the data layout and patterns, the builtins' expansions, the program exit, the emission
primitives) and the skeleton of `build` (monomorphization, defunctionalization, naming,
reachability, runtime functions); the entry wrapper parses Int and Nat arguments by its own
transcription of `docs/spec/choices.md` C18 (`refArgument`), and the runtime functions (`hi%out`,
`hi%writeAll`, `hi%flush`, `hi%writeInt`, `hi%readAll`) have reference MIR forms
(`crates/hi-mir/src/reference.rs`). Each built function proved equal to its reference lowering (the same
text or by value graph; a checked operation or division whose operands the graph shows constant
and harmless is pure there) claims `reference-lowering`; the module's claims share one payload,
the encoded CORE module, target, CPU and constants and the proved functions' texts, and the
checker rebuilds the reference lowering from that CORE and proves every text again. Tensor
expressions are not covered. A lowering stage cannot be undone: a build-stage function not
proved equal to its reference lowering and an unproved lowering record
`PassValidation.Unverified` with the reason and no claim for the change, and the compiler reports
their passes `unverified`, never certified; a changed record without a claim fails the
compilation.

Machine code is validated after encoding (`crates/hi-encode/src/validate.rs`, `crates/hi-encode/src/lift.rs`, `crates/hi-encode/src/vg_alloc.rs`; `encode_object` locates
functions and blocks). Every x86-64, AArch64, RISC-V and eBPF function is decoded by an
independent decoder (`iced-x86` for x86-64, `disarm64` for AArch64, `riscv-decode` for RISC-V,
`wasmparser` for Wasm, and RFC 9669 instruction decoding in `crates/hi-encode/src/decode.rs` for eBPF): every byte must
decode, blocks start on instruction boundaries, jumps land on boundaries or function starts, calls
on function starts — a failure is an encoder bug and aborts the build. The decoded code is then
lifted by its architectural semantics into allocated MIR over machine registers (one block per
machine basic block; flags as the last compare's operands; prologue and epilogue checked against
the frame and skipped) and its value graph (`valueGraphAllocated`: registers start as `entry`
values, calls clobber the ABI's caller-saved registers, division is one `idiv` effect; on x86-64 an
atomic get is a load, the seq_cst load of the C++-to-x86-TSO mapping) is proved equal to the
allocated MIR's: a `machine-value-graph` claim. Byte loads and stores (x86-64 `lea r10, [base +
index]` then `movzx r32, byte [r10]` or `mov byte [r10], r8`) lift to `loadb`/`storeb` of base and
index. The AArch64 lifter covers immediate forms (movz/movn, logical and add/sub immediates,
lsl/lsr/asr), checked arithmetic (adds/subs + b.vs, smulh/mul/cmp + b.ne to the overflow exit),
byte loads and stores, constant addresses (adrp + add), the callee-saved pairs and the entry: its
stack guard and arena mapping as axioms, `add xN, sp, #frame` as the argument block. The RISC-V
lifter covers the base, M, Zba and Zbb integer instructions, loadImm constants, set-on-compare
(slt/seqz/snez/xori), element and byte addresses, both select forms (Zicond czero pairs and mask
arithmetic), calls, spills, frames and the entry's runtime sequences. The eBPF lifter
(`crates/hi-encode/src/lift.rs`) covers ALU64, lddw, jumps, bpf-to-bpf calls and r10 spill slots. Exits the
encoders make (overflow, arena exhaustion) call `hi%flush` first when the module buffers its
output; the lifters treat that call as part of the exit. Floating point lifts on every target: SSE2 moves,
arithmetic and `cmpsd` masks (their low bit the comparison), AArch64 `fmov`/`fadd`…/`fcmp` +
`cset`/`scvtf`/`fcvtzs` and d-register spills and saves, the RISC-V D extension's moves,
arithmetic, `feq`/`flt`/`fle` (`xori 1` after `feq` is `ne`), `fcvt.d.l` and `fld`/`fsd`. So do
the atomics on the word at an element address: x86-64 `xchg`, `lock xadd`, `lock cmpxchg`;
AArch64 `ldar`, `stlr`, FEAT_LSE `ldaddal` and `casal`; RISC-V the fenced `ld`/`sd`, `amoadd.d`;
and `mfence`/`dmb ish`/`fence rw, rw`. System calls lift by inverting `linuxSyscall` (the kind
whose number and constant arguments the registers hold). Runtime sequences with internal control
flow are lifted as axioms (`crates/hi-encode/src/lift.rs`, like a verified compiler's builtins), matched
exactly — opcode, register, constant and branch target — as their MIR operation: the arena
reservation, stack guard and argument parsing of the entry, allocation, the x86-64 `bsr`/`bsf`
forms of clz and ctz and saturating `cvttsd2si` sequence, the AArch64 `rbit` + `clz` and
`cnt` + `addv` pairs, the RISC-V NaN-masked `fcvt.l.d`, the exclusive-pair (`ldaxr`/`stlxr`,
`lr.d`/`sc.d`) loops of fetch-and-add and compare-and-swap, the x86-64 SSE2 and AVX2 fill and
copy loops of `OpVector`, and every AArch64 NEON and RISC-V RVV vector loop: the encoder's loop
for each of the function's vector programs over its staged operands (bases and count in fixed
registers, invariants in d18–d25 or ft0–ft1, moved there by a parallel copy lifted like any
other), compared word for word.
Reads and writes of the arena pointer are the heap mark and reset. Wasm functions are lifted from
the stack machine (`crates/hi-encode/src/lift.rs`): the module's sections are decoded independently, the
operand stack is evaluated symbolically over the encoder's local layout (parameters, a local per
color, a local per spill slot), a comparison stays symbolic until a branch, `select` or
`i64.extend_i32_u` consumes it, `i64.load`/`store` addresses must be base + (index << 3) (base +
index for bytes), wrapped to 32 bits on wasm32, structured control becomes blocks, and the runtime
sequences (allocation, the argument vector, WASI calls, vector loops, atomics, spawn, join and, on
wasi-threads, heap resets) are axioms matched byte for byte against their canonical encoding, as
are a wasi-threads module's `wasi_thread_start` (the child's half of spawn) and its entry's
copy of the passive constant segment; constant addresses are the data
layout's. A function whose lift or proof fails keeps a `decoded` claim (Wasm: its body decoded
with balanced control), re-checked structurally (its payload lists the calls into other objects,
whose fields the linker fills), and `Report.MachineDecoded` records it with the reason — the
instruction outside the lifted subset or the step of the proof that failed. `hic --json` reports
them in the `I.BACKEND` facts `machine_proved` and `machine_decoded`; the manifest's
`machine_validation` is `proved`, `partial: …` with every function not proved and its reason, or
`none` for `--emit=llvm`, and `--strict` (and `himanifest verify --strict`) rejects anything but
`proved` or `none`. Under `--backend=llvm` llc's object is validated before it is linked
(`crates/hi-encode/src/lift_llvm.rs`, see LLVM below). Not lifted:
spawn and join (`clone`, `futex`, the child's stack) on the native targets. The records
(`Report.Validation`) become one `cert.ReflCert` per backend pass in the compiler, whose `bdd`,
`ring`, `fold`, `magic-division`, `value-graph`, `machine-value-graph` and `tensor-equal` claims
`ReflCert.Verify` re-checks, and its `equations`, `ranges`, `decoded`, `block-order`, `witness-simulation` and
`reference-lowering` claims through the backend's `ClaimCheckers`.

Between SCC visits, callees are inlined (`crates/hi-mir/src/inline.rs`) as planned for the whole call graph by
`plan_inlining`, re-planned before each caller with the current (already
optimized) callee sizes and the processed callers' calls pinned: per legal caller→callee edge,
inline or keep, minimizing total live code size plus 6 × the loop- and profile-weighted call count
of kept edges, under the caller cap and size budgets; ties go to fewer inlined edges, then the
earliest inlined edge. Every function reachable from the entry or a root (export, spawned or
address taken) has code somewhere, so only liveness is open; with q(f) the size of one copy of f
plus the kept call costs inside it, the cost is Σ over live f of q(f), and the weakly connected
components of the reachable call graph are solved independently. The search (`planSearch`)
branches on the liveness of the functions not forced alive (roots and callees of pinned or
illegal calls): once liveness is fixed, the cost is separable — a dead function's calls are all
inlined, every call into a live one independently takes the cheaper of keeping and inlining — so
a decided leaf is solved in one callees-first pass, and only a broken size cap or a live function
left without a kept call branches further on single edges. The bound is that pass with undecided
callees taking the cheaper option free (relaxing the fixed charge of keeping a function alive and
the caps), plus penalties that each price an edge's loss over its cheaper option once per lower
bound on its caller's copies: per undecided function, the smaller of its own copy and the losses
of inlining all its kept calls; per live function whose calls all prefer inlining, the least loss
of keeping one; per function over its cap, the fractional-knapsack least loss that makes room. No
loss is counted twice, so the bound is admissible and pruning keeps the search exact. Every node
also scores its relaxed assignment exactly; a better one becomes the incumbent and is polished by
local search over liveness (repairing broken caps by keeping calls), so the incumbent, seeded
with the previous plan, is near optimal after the first dive and the rest of the search is the
proof. Branching takes the undecided function whose options differ most in the bound. On
`kernels2.hi` each of the 33 plans (up to 81 free edges, 43 liveness choices) is proved optimal in
under 100 nodes, a few milliseconds in all; on random call graphs of 260 functions with binding
size budgets, in at most a few hundred thousand nodes. Past 2^20 nodes in one component the search
stops with its incumbent, counted in `Report.InlineBudgetHits`; `Report.InlinePlansExact` counts
the plans proved optimal and `Report.InlineSearchEvals` the nodes, and plans proved optimal are
memoized by content for the module's next lowering. Opt ≥ 3 (the default is 4) adds BDD-verified
superoptimization of every block, hot or cold, over windows of two to four instructions
(`crates/hi-mir/src/superopt.rs`).

After optimization (`crates/hi-mir/src/postopt.rs`): constant_time functions may not branch on, address with, divide
by or pass to non-constant-time callees their secrets (ct-restrict; ct-branchless if-converts every
convertible branch); flow contracts are re-verified on the IR after every round (flow-check-ir);
no_alloc and `allocation ≤ 0` functions and their callees contain no allocation
(no-alloc-verify, the machine-level counterpart of the kernel's measured allocation bound); a
`tick e` lowers to e; per-function worst-case instruction
and cycle bounds go into the report (grade-propagate, wcet-report): loops with a constant trip
count from the induction-variable analysis cost trips × their longest iteration, collapsed
innermost first so nests multiply; on Linux targets the entry wrapper's loops that walk a
command-line argument to its NUL are bounded by MAX_ARG_STRLEN (131072 bytes) per argument;
other loops and recursion are ω. Grades are named by source declaration (a worker by its
function's name, the entry wrapper `main$entry`); a user function inlined away keeps the grade
of its optimized body just before its removal;
`@[size(n)]` bounds the encoded bytes and inlining. Contract-checked functions are not inlined.

## Threads and atomics (`crates/hi-mir/src/build.rs`, `crates/hi-encode`)

`spawn f x` maps an 8 MiB stack and `clone`s a thread (CLONE_VM…THREAD with PARENT_SETTID and
CHILD_CLEARTID on a task block's tid word); the child maps its own arena, runs `apply%1(f, x)`,
stores the result and `exit`s, after which the kernel clears the tid and wakes `join`, which waits
with FUTEX_WAIT. Programs leave with `exit_group`. Threads share values and `Shared` words, which
only `atomic_get/set/add/cas` access, so HILANG code is data-race free and seq_cst atomics give
sequential consistency; C code a spawned function calls (its row may name `ffi`) answers for its
own shared memory (choices.md C21). Atomics follow the C11 seq_cst mappings: x86 mov/xchg/lock xadd/lock
cmpxchg (checked against the x86-TSO model in `crates/hi-domains/src/domains/systems.rs` and `data_algo.rs` over all two-thread litmus
programs), AArch64 ldar/stlr with ldaddal/casal on LSE CPUs and ldaxr/stlxr loops otherwise,
RISC-V fences, amoadd.d.aqrl and lr/sc, Wasm
i64 atomics. Wasm has no threads under WASI preview1: `spawn` runs the function to completion.
`wasm32-wasi-threads` (feature `threads`) follows the wasi-threads proposal: every thread is an
instance of the module over one shared memory imported as `env.memory` (at most 4 GiB), so the
arena globals and the engine stack (every local and spill slot) are per thread, and the constant
pool is a passive segment `_start` copies to address 0 and drops. `spawn` stores 1 + the index of
the spawned function among the module's spawn targets to the task's tid word and calls wasi's
`thread-spawn(task)` (exit 71 when refused); the host runs the export
`wasi_thread_start(tid, task)` in a new instance, which takes a fresh 4 MiB arena chunk, calls
the function the word names, stores the result, atomically stores 0 to the word and notifies it;
`join` waits with `memory.atomic.wait64` while the word is non-zero. Node has no `thread-spawn`,
so the execution matrix runs these modules under a worker_threads shim (`verify.Runner`).

## C functions (`crates/hi-mir/src/cabi.rs`, `crates/hi-codegen/src/crt.rs`; choices.md C21)

`crates/hi-mir/src/cabi.rs` places a foreign call's arguments and results by the platform C ABI (System V x86-64,
AAPCS64, RISC-V LP64D): integers and pointers in integer registers, doubles in vector or FP
registers (RISC-V falls back to integer registers when they run out), structs by value by their
classification (registers, or a copy whose address is passed), a struct result in registers or
through the hidden pointer (rdi, x8, a0), the RISC-V sign extension of `uint32_t`, and AL as the
vector-register count of an x86-64 variadic call. The placement is a `CConv` on the call's
`Signature` (printed and parsed in the textual IR), so the allocator and encoders follow it.
`Build` lowers a call of a foreign function to an external call whose relocation names the C
symbol; narrow results are extended, and a `Nat` result is checked non-negative (exit 80).
`c_function f` is the address of the wrapper `f$c` and `@[export("c", sym)]` defines `sym`: each
takes C arguments, runs the worker and returns by the C ABI. Callback parameters pass the closure
entry of their arity and the closure as the environment.

The arena registers are HILANG's own convention, so they cross the boundary through the thread's
arena record (arena pointer, limit, profile base): a C call stores them before it calls and
reloads the pointer afterwards, a function C calls loads them on entry and stores the pointer
back on return (and never tail-calls). The record sits at a fixed offset from the thread pointer
(fs:[0] + 0x40 on x86-64, tpidr_el0 − 32 and tp − 32 on AArch64 and RISC-V), inside the TLS area
the linker reserves (`crates/hi-codegen/src/link.rs`). Lifting refuses a call by the C ABI, so such
functions keep the level-1 check.

When C objects or archives are linked (`hic --link`, hibuild's `link`), codegen adds the startup
object (`crates/hi-codegen/src/crt.rs`) and makes it the entry: it copies the TLS image into the main thread's block and
sets the thread pointer, seeds the stack-protector canary from AT_RANDOM (fs:0x28 and
`__stack_chk_guard`), runs `.preinit_array`/`.init_array`, and jumps to `_start`;
`__stack_chk_fail` exits 81. The backend option `c_runtime` then makes `spawn` carve each child a
TLS area of the same layout from the top of its stack mapping, copy the image, and clone with
CLONE_SETTLS, so every thread has its own thread pointer, `__thread` variables and arena record.
The lifters match this spawn as they match the plain one (`crates/hi-encode/src/lift.rs`),
each address of a `__hi_tls_*` symbol checked against its relocation.
Freestanding builds refuse foreign calls and functions C calls (`CapForeign`): there is no C
runtime.

## Domain artifacts (`crates/hi-compiler/src/lower.rs`, `crates/hi-domains/src/registry.rs`)

`hic --emit qasm|qnode|magic|surface|snn-ir|neuro|analog|spirv|proverif|qnn-milp|r1cs|plonk|ivc|fhe|mpc|verilog|mealy|cgra|p4|rt-schedule|rt-evidence|edge-placement|energy-placement|failover-plan|llm-grammar` lowers the module's single domain
program instead of compiling it. The emit modes are the emitter tables of the domain pass modules
(`hi_domains::DOMAIN_EMITS`), each validating its artifact: OpenQASM 3 for a quantum circuit (read
back by the QASM parser; tests also run the reference `openqasm3` parser), the R1CS of a ZK
circuit as JSON (its witness checked) or its PLONKish arithmetization (gates qL·a + qR·b + qO·c +
qM·a·b + qC = 0 and the copy permutation σ, checked on the witness), and Verilog for an HLS
design, simulated against the design's dataflow (tests also simulate it with Icarus Verilog).

The arithmetic artifacts are compiled from ordinary total functions, read through the data-flow
graph of `crates/hi-domains/src/dfg.rs` and selected by an attribute:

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

## Profile-guided optimization (`crates/hi-mir/src/build.rs`)

`hic --profile-generate` counts every block of the module as `build` made it; the counters sit at
the arena base (R13, x26, s9, Wasm global 2) and every exit writes them to `hilang.profile` with the
module's shape digest. Counts precede target code generation, so every target writes the same
profile. `hic --profile-use=FILE` checks the digest, marks never-run blocks of executed functions
cold and blocks run at least 1/16 as often as the hottest one hot: cold blocks go off the hot path
and weigh 1 in the inlining plan against 4 for normal and 16 for hot call sites, and both weigh
spill costs.

## Matrices (`crates/hi-mir/src/tensor.rs`)

A `Matrix` is an arena block `[rows, cols, data…]` of Int elements, row-major, the value pointing at
the data. `matrix_new`, `matrix_get`, `matrix_set`, `matrix_rows` and `matrix_cols` lower like
arrays (shape and bounds checks exit 70). Each maximal tree of `matrix_add/sub/mul/transpose/scale`
is optimized during `Build` by a tensor e-graph saturated with the matrix-ring identities over
Z/2^64 (transposition of sums, scalings and products, associativity, both distributive laws,
scalar movement, commutativity of sums; to a fixpoint within 2^16 nodes). A tree whose extraction
differs from the written one is a `tensor-equal` claim (both expressions), which `cert` decides by normalizing each in the free algebra with transposition over Z/2^64 (no rule name is trusted). Classes carry symbolic shapes; extraction minimizes multiply-adds (r·k·c per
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

- Register allocation (`crates/hi-mir/src/regalloc.rs`): liveness bit sets, interference graph, iterated register
  coalescing with per-node K from target clobber masks, biased coloring (move partners, ABI hints,
  two-address ties), spill slots as memory operands, constant rematerialization, spill-slot coloring.
  Opt 4 uses PBQP (R0/RI/RII + RN, copy costs in edge matrices).
- Target register files: `crates/hi-mir/src/regfile.rs`; colors are hardware register numbers (FP registers from
  16 on x86-64, 32 on AArch64 and RISC-V). x86-64: the 13 GPRs other than rsp/r10/r11 (with BMI2
  a variable shift neither needs nor clobbers RCX). AArch64: x0–x7, x9–x15, x19–x28 (x8, x16, x17
  are encoder scratch; x18, x29, x30 never allocated). RISC-V: a0–a7, t3–t6, s0–s11 (t0–t2
  scratch). eBPF: r0–r3, r6–r9 (r4/r5 scratch; the kernel preserves a caller's r6–r9). Allocating
  modules reserve the arena pointer/limit (r15/r14, x28/x27, s11/s10) and instrumented ones the
  profile base (r13, x26, s9). The HILANG handler environment travels as an ordinary argument
  (evidence passing), so no register is reserved for it. Functions save only the callee-saved
  registers they write (AArch64 in stp/ldp pairs, d8–d15 with stp d).
- Instruction scheduling (`crates/hi-mir/src/postopt.rs`, opt ≥ 1, native targets): a list scheduler per block on
  the out-of-SSA program before allocation, by critical path under a per-target latency model,
  keeping data dependences (RAW/WAR/WAW), the order of effects, calls as barriers and a register
  pressure limit; translation-validated by value graphs (an unproved schedule is undone).
- `--emit=asm` (`crates/hi-encode/src/listing.rs`, `format_object_assembly`): the encoded bytes decoded back by the validation
  decoders — Intel syntax for x86-64, GNU syntax for AArch64 and RISC-V (ABI register names), the
  kernel's eBPF assembler syntax and WAT for Wasm — with function and block labels and branch
  targets and relocations named symbolically.
- Calling convention: arguments 0–5 in rdi, rsi, rdx, rcx, r8, r9 on x86-64, 0–7 in x0–x7 on
  AArch64 and a0–a7 on RISC-V; the rest are stored by the caller into an outgoing area at the bottom
  of its frame, so they sit just above the return address (x86-64) or the callee's frame
  (AArch64, RISC-V). Wasm functions take native parameters (one type per arity); eBPF calls take
  at most 5 arguments (r1–r5).
- Proper tail calls (`crates/hi-mir/src/postopt.rs`, choices.md C23): the tail-calls stage (`expose_module_tail_calls`,
  every level, after the optimizer) gives each call in tail position its own return, the LIR check
  rejects one without it, and each encoder makes it a jump: native targets tear
  the frame down and jump (callee-pops stack arguments), Wasm emits `return_call(_indirect)`, the
  LLVM path `musttail` under `tailcc` — on RISC-V, whose LLVM has no `tailcc`, under the C
  convention with one uniform prototype (`crates/hi-codegen/src/llvm.rs`). eBPF copies
  into a function the bodies of the members of its call-graph component its tail calls reach,
  each behind a header of parameter phis, and makes those tail calls jumps; its remaining calls
  are acyclic and at most 8 frames deep. The lifters accept a call in tail position only from a
  tail jump (`check_tail_jumps`; eBPF's bounded calls excepted).
- x86-64 encoder (`crates/hi-encode/src/encode_x86_64.rs`): immediate and LEA forms, fused CMP+Jcc, SETcc, CMOVcc, LEA
  shift-add fusion (registers tied by `tie_shift_adds` before allocation), sibling tail calls, red-zone leaf frames, saved callee-saved registers only,
  branch relaxation (rel8/rel32), 16-byte aligned loop heads with multi-byte NOPs.
- Self-contained code is linked by `crates/hi-codegen/src/link.rs` into a static PIE
  without interpreter; manifest notes stay unmapped. x86-64 images carry a GNU property
  note with the ISA level the CPU features need and the IBT/SHSTK claims the `ibt`/`shstk`
  features enable (Target CPU above).
  Other images are fixed-address `ET_EXEC` files with every address resolved at link time; no
  output needs a dynamic loader, GOT, PLT or load-time relocation.

## eBPF programs (`crates/hi-encode/src/encode_bpf.rs`, `crates/hi-codegen/src/bpf.rs`)

A `bpfel-unknown-none` program is what libbpf loads (choices.md C19; the language side is
`std/bpf.hi`).

- **Program type.** The entry's one parameter is a std::bpf context (`XdpMd`, `SkBuff`, `PtRegs`,
  `TraceCtx`, single-field types, so the word the kernel passes in r1); its type is the program
  type (`EntryShape.Context`), `@[section("kprobe/fn")]` names the attach point (required for
  kprobes and tracepoints; `xdp` and `socket` by default) and `@[license("…")]` the license
  (`Dual MIT/GPL` by default). An entry without a context keeps the old shape (Int arguments
  read as 0) and its code stays in `.text`.
- **Maps.** A parameterless function with `@[bpf_map(kind, n)]` of type `Map k v` (hash,
  lru_hash, percpu_hash), `ArrayMap v` (array, percpu_array: 4-byte keys) or `RingBuf` is a map;
  `BPFProgram.Maps` holds their kinds, key and value types (Int/Nat words) and sizes. The
  declaration's function is `hi_bpf_map$name`, an `lddw rX, map` (src_reg 1) with an
  `R_BPF_64_64` relocation; its body and constant facts are ignored.
- **Helpers.** `perform Bpf.op(…)` lowers (`lowerBpf`, both builders) to a call of a runtime target
  `hi_bpf_*` whose static parameters (map, context offset and size, packet read size, printk
  format in hex) are in its name, so they stay constants whatever the optimizer does; the calls
  are impure externals (`bpfRuntimeExternals`) clobbering the caller-saved registers. The
  encoder expands them: stack operands (keys, values, the format) are staged in scratch words
  below the spill slots (`bpfSpillBytes` counts them); operands needed after the helper call are
  reloaded from the stack; a lookup's result is dereferenced only after its null check; `mapAdd`
  is lookup + atomic add, else `BPF_NOEXIST` insert, retried once on `EEXIST`; a packet read
  bounds a register offset to 0..65535 (MAX_PACKET_OFF), compares `data + off + size` with
  `data_end` and reads through the compared pointer at a negative offset, then byte-swaps to
  big-endian (socket filters use `bpf_skb_load_bytes`). Context reads are checked against the
  program type's fields. Parallel moves break cycles through a free register, never xor:
  the verifier rejects arithmetic on context and map pointers.
- **Object.** The entry is in the program's section, every other function in `.text` (calls
  from the entry carry `R_BPF_64_32` against the callee, imm −1); `.maps` holds one definition
  per map (a global `STT_OBJECT`); `license`; `.BTF` describes the maps as libbpf's BTF-defined
  maps (`int (*type)[T]`, `int (*max_entries)[N]`, `K *key`, `V *value` in a `.maps` DATASEC)
  and every function (FUNC + FUNC_PROTO, the entry global); `.BTF.ext` has func_info per code
  section and, with debug positions, line_info (a row at every function start, strictly
  increasing). Relocations are `SHT_REL` (`link.Section.Rel`).
- **Model** (`crates/hi-emu`): `crates/hi-emu/src/btf.rs` parses and checks BTF and BTF.ext as the kernel does;
  `crates/hi-emu/src/bpf.rs` loads an object like libbpf (program section, called `.text` functions appended,
  calls and map loads relocated, maps from BTF, func_info/line_info against the subprograms);
  `crates/hi-emu/src/bpf_verify.rs` and `crates/hi-emu/src/bpf_maps.rs` check the verifier's structural rules (helpers per program type and license,
  reachability, jumps within subprograms, call-graph limits) and run the program with typed
  registers (scalar, ctx, fp, pkt, pkt_end, map_ptr, map_value, map_value_or_null): pointer
  arithmetic, packet accesses below a range proven by a `data_end` comparison, null checks,
  initialized stack, pointer spills and helper argument types are enforced on the executed path;
  maps, ring buffers, per-CPU values, trace_printk, redirect and skb loads are modeled.
- **Stack frames** (`crates/hi-mir/src/postopt.rs`, stage `bpf-stack`, relation `bpf-stack`). After optimization
  every allocation of at most 64 words whose address does not escape (only word loads, stores,
  releases and prefetches through copies, constant offsets and same-offset phis, and passing it
  to a parameter of a module function that accepts a block) and that, in a loop, lives within
  one iteration (members and uses inside its innermost loop, no member phi at that loop's
  header) moves to the frame: blocks are laid out from r10 down (spill slots and helper scratch
  below them), zeroed at the allocation with constant-offset stores, and accessed by
  `frameload`/`framestore`. A constant index is an r10-relative access; a variable one is
  `if idx > w−1 goto trap; idx <<= 3; idx += r10` then the access, the bound the verifier needs
  (the trap exits 70; MIR accesses stay in their blocks, so it never fires). The analysis is
  module-wide, callees first: a parameter accepts a block when its web does not escape (a
  function may return its parameter's address at one offset: it returns 0, as the verifier
  rejects a returned stack pointer, and its callers use the address they passed); callers
  first, a function's calls are grouped by the block shape (word d of a w-word block) they pass
  to its used parameters: the function serves the first group and each other group calls a
  clone, `f$w<w>` (`f$w<w>d<d>` when d ≠ 0; `_`-separated per parameter, `n` for no block),
  placed as a function of its own. A passed block is `frameaddr` (`mov r, r10; r += −off`); in
  the callee a constant index is a load or store at the parameter plus 8·k (the verifier knows
  the address per call site), a variable one `blockload`/`blockstore` of the w-word block 8·d
  below the parameter, bounded like a frame access. The claim's payload is the module's before
  texts; its checker replays the whole placement, clones included (a clone's claim starts from
  its original's before text). Anything else on the heap is a `LimitError` (`heap`, or
  `large-frames` beyond 512 bytes; frame sums checked per call chain).
- **Ending the program** (`crates/hi-mir/src/postopt.rs`). eBPF's `exit` returns from a subprogram, so a
  subprogram that may end the program (an exit, a bounds trap, a call of one: it raises) takes
  the address of a trap flag in the entry's frame after its arguments (at most 4 then) and keeps
  it in a trap word below its scratch words; the entry zeroes the flag first. Ending the
  program sets the flag and exits with the status in r0; after each call of a raising function
  the caller loads the flag and, when set, exits at once with r0 unchanged, so the entry
  returns the status. The lifter reads the prologue store as a prologue, a raise as the exit,
  a flag argument + call + check as the call; it reads r10-relative words of the frame area as
  one-word frame blocks, collapses bounded sequences into frame or block accesses (their trap
  ending the program in any function), `mov r, r10; r += −k` into `frameaddr` and other
  doubleword accesses into loads and stores. The VM tracks the verifier's scalar bounds
  (`crates/hi-emu/src/bpf_verify.rs`, `Tnum` + `BpfBounds`): variable-offset stack accesses, also through a caller's frame address,
  must be bounded, aligned and over initialized bytes only.
- **Not supported.** Floats, threads, escaping or variable-length arrays and boxed data, strings
  other than a trace_printk format literal: the verifier admits no allocator.

## Testing

`crates/hi-verify/src/fuzz.rs` and `crates/hi-mir/tests/` generate and test terminating programs (including bit counting and and-not) and
check the reference interpreter (`crates/hi-mir/src/interp.rs`) against every stage (optimized SSA, and-not
formation, out-of-SSA, native x86-64 execution) at opt 0, 1, 3 and 4, alternating the x86-64
baseline with the host's CPU features. The compiler's execution cases run natively for the
baseline and `native`, and under qemu for each architecture's baseline on a CPU model without the
extensions (cortex-a53; rv64 with Zba/Zbb/Zbs/Zicond off) and its full level on `max`.

## Objects, linking and debug information

`hi-encode` returns a relocatable `EncodedObject` / `Object` (`crates/hi-mir/src/types.rs`, `crates/hi-encode/src/lib.rs`): the machine code, one `FuncMap`
per function, the constant pool and the relocations the encoders leave to the linker.
`crates/hi-codegen` writes it as an ELF object (`--emit=obj`) or links it with `crates/hi-codegen/src/link.rs`
(`--emit=elf`).

- **Constants.** A string literal is the address of its copy in `.rodata` (`OpDataAddr`), laid
  out like an arena string (length word, bytes, NUL); equal literals share one copy. The address
  is PC-relative on every ISA: x86-64 `lea r, [rip+d]` (`R_X86_64_PC32`), AArch64
  `adrp`+`add` (`ADR_PREL_PG_HI21`, `ADD_ABS_LO12_NC`), RISC-V `auipc`+`addi`
  (`PCREL_HI20`, `PCREL_LO12_I`), Wasm a data segment at address 0 below the arena. eBPF
  programs have no constant pool.
- **Linking.** `crates/hi-codegen/src/link.rs` reads ELF64 objects, merges sections by name in input order,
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
  their span through the optimizer's queries by value (`crates/hi-encode/src/debug.rs`, `crates/hi-codegen/src/dwarf.rs`). Every call the inliner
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
  `crates/hi-codegen/src/runtime.rs` first: `_start` sets the stack pointer, clears `.bss`, copies `.data`,
  calls `hi_main` and halts (`hi_halt`: QEMU isa-debug-exit on x86-64, PSCI `SYSTEM_OFF` on
  AArch64, SBI System Reset on RISC-V); `hi_write` is the console (COM1, PL011, SBI DBCN).
  The program's code uses only those: exits and traps pass their code to `hi_halt`, writes call
  `hi_write`, the arena is `[__hi_arena_start, __hi_arena_end)`, the argument block is a zero
  word (no command line), no stack guard is installed, and reading or opening files and threads
  are compile-time errors — the image's only system-call instructions are the startup object's
  SBI `ecall`s on RISC-V (`crates/hi-codegen/src/runtime.rs`, `crates/hi-codegen/src/image.rs`).
  `--image=bin` is the memory image from the lowest loaded address, `--image=hex` Intel HEX.
- **LLVM.** `--emit=llvm` translates the optimized SSA MIR (`hi_mir::lower`) into LLVM IR with
  the custom backend's semantics: checked arithmetic and divisions trap with the C2 codes, the
  arena is reserved with `mmap`, system calls are inline assembly and `_start` reads argc/argv.
  `--backend=llvm` compiles it with `llc` and links it with `ld.lld`; without them the build
  fails with an error naming the missing tool. It builds Linux programs only, and profiling uses
  the custom backend. The runtime (`_start`, the arena setup and the checked-arithmetic,
  division, allocation and exit helpers) is module assembly (`crates/hi-codegen/src/llvm.rs`), checked
  instruction by instruction in llc's object; every function's x86-64 code there is lifted
  (`crates/hi-encode/src/lift_llvm.rs`) into MIR over the machine's locations, with the stack as words at
  offsets from the entry stack pointer, callee-saved registers and the stack pointer required to
  hold their entry values at returns, and a call to a helper read as the MIR operation it
  implements, and its value graph is proved equal to the MIR's (before register allocation) by
  `hi-vg`. llc runs without tail duplication and loop strength reduction, whose rewritten loops the
  prover does not relate back. The object is then linked as it is, the manifest note added as an
  object of its own. AArch64 and RISC-V code are lifted and proved the same way (`crates/hi-encode/src/lift_llvm.rs`): compressed instructions are lifted as the
  instructions they expand to, auipc pairs as the addresses they form, `amoswap.d.aqrl` and
  `amoadd.d.aqrl` as atomic set and add, a load between `fence rw,rw` and `fence r,rw` as an
  atomic get, and an `lr.d`/`sc.d` compare-and-swap loop as one compare-and-swap; its runtime,
  spawn and join included, is uncompressed module assembly checked like the others'. Relaxation
  relocations are refused: a linker relaxing the code would rewrite what was proved.
