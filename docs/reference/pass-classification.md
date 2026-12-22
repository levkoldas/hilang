# Pass classification

Each of the 529 passes is classified by what implements it on HILANG:

| Mechanism | Passes |
|---|---|
| frontend | 20 |
| core | 14 |
| domain | 452 |
| backend | 41 |
| none | 2 |

| Pass | § | Mechanism | Implementation |
|---|---|---|---|
| `lex` | 4.3 | frontend | crates/hi-syntax/src/lexer.rs |
| `parse` | 4.3 | frontend | crates/hi-syntax/src/parser.rs |
| `layout` | 4.3 | frontend | crates/hi-syntax/src/parser.rs |
| `expand` | 4.3 | frontend | crates/hi-syntax/src/expand.rs |
| `names` | 4.3 | frontend | crates/hi-core/src/modules.rs |
| `elaborate` | 4.3 | frontend | crates/hi-core/src/elaborator.rs |
| `unify` | 4.3 | frontend | crates/hi-core/src/unify.rs |
| `refine` | 4.3 | frontend | crates/hi-core/src/formula_elab.rs |
| `effects` | 4.3 | frontend | crates/hi-kernel/src/effects.rs |
| `grades` | 4.3 | frontend | crates/hi-kernel/src/effects.rs |
| `linear` | 4.3 | frontend | crates/hi-kernel/src/qtt.rs |
| `sessions` | 4.3 | frontend | crates/hi-kernel/src/data_term.rs |
| `capabilities` | 4.3 | frontend | crates/hi-kernel/src/qtt.rs |
| `flow` | 4.3 | frontend | crates/hi-kernel/src/typecheck.rs |
| `termination` | 4.3 | frontend | crates/hi-kernel/src/data_term.rs |
| `coverage` | 4.3 | frontend | crates/hi-kernel/src/typecheck.rs |
| `laws` | 4.3 | frontend | crates/hi-kernel/src/data_term.rs |
| `repr` | 4.3 | frontend | crates/hi-kernel/src/data_term.rs |
| `core-check` | 4.3 | frontend | crates/hi-kernel/src/lib.rs |
| `seal` | 4.3 | frontend | crates/hi-core/src/lowering.rs |
| `proof-rewrite` | 4.4 | core | crates/hi-core/src/midend.rs |
| `bce` | 4.4 | core | crates/hi-core/src/midend.rs |
| `contract-specialize` | 4.4 | core | crates/hi-core/src/midend.rs |
| `pre-minversion` | 4.4 | core | crates/hi-core/src/midend.rs |
| `dead-total-dce` | 4.4 | backend | crates/hi-mir (stages dce, pipeline) |
| `speculate-pure` | 4.4 | backend | crates/hi-mir (stages aegraph, pipeline) |
| `licm` | 4.4 | backend | crates/hi-mir (stages aegraph, pipeline) |
| `law-egraph` | 4.4 | backend | crates/hi-mir (stages aegraph, pipeline) |
| `smt-peephole` | 4.4 | core | crates/hi-core/src/midend.rs |
| `check-erasure` | 4.4 | core | crates/hi-core/src/lowering.rs |
| `evidence-inline` | 4.4 | backend | crates/hi-mir (stages build) |
| `effect-fuse` | 4.4 | core | crates/hi-core/src/midend.rs |
| `exn-to-join` | 4.4 | backend | crates/hi-mir (stages build) |
| `modref-precise` | 4.4 | backend | crates/hi-mir (stages memory, pipeline, call-summary) |
| `no-alloc-verify` | 4.4 | backend | crates/hi-mir (stages noalloc) |
| `cold-layout` | 4.4 | backend | crates/hi-mir (stages layout) |
| `io-syscall-lower` | 4.4 | backend | crates/hi-mir (stages build) |
| `atom-linearize` | 4.4 | core | crates/hi-core/src/midend.rs |
| `session-lower` | 4.4 | backend | crates/hi-mir (stages build) |
| `handler-specialize` | 4.4 | backend | crates/hi-mir (stages build) |
| `alias-eliminate` | 4.4 | backend | crates/hi-mir (stages memory, pipeline) |
| `inplace-update` | 4.4 | core | crates/hi-core/src/midend.rs |
| `lifetime-place` | 4.4 | core | crates/hi-core/src/midend.rs |
| `stack-color` | 4.4 | backend | crates/hi-mir (stages regalloc, encode) |
| `region-arena` | 4.4 | backend | crates/hi-mir (stages regions) |
| `unbox` | 4.4 | backend | crates/hi-mir (stages build) |
| `sentinel-repr` | 4.4 | backend | crates/hi-mir (stages build) |
| `tag-minimize` | 4.4 | backend | crates/hi-mir (stages build) |
| `copy-elide` | 4.4 | backend | crates/hi-mir (stages regalloc, encode) |
| `grade-propagate` | 4.4 | backend | crates/hi-mir (stages ssa) |
| `unroll-by-grade` | 4.4 | backend | crates/hi-mir (stages unroll, pipeline) |
| `branch-shape` | 4.4 | backend | crates/hi-mir (stages cfg, pipeline) |
| `vectorize` | 4.4 | backend | crates/hi-mir (stages vectorize, pipeline) |
| `reg-pressure` | 4.4 | backend | crates/hi-mir (stages regalloc, encode) |
| `inline-budget` | 4.4 | backend | crates/hi-mir (stages inline) |
| `superopt-block` | 4.4 | backend | crates/hi-mir (stages superopt) |
| `simd-synth` | 4.4 | backend | crates/hi-mir (stages vectorize, pipeline, build) |
| `wcet-report` | 4.4 | backend | crates/hi-mir (stages ssa) |
| `size-budget` | 4.4 | backend | crates/hi-mir (stages size) |
| `ct-restrict` | 4.4 | backend | crates/hi-mir (stages ct) |
| `ct-branchless` | 4.4 | backend | crates/hi-mir (stages cfg, pipeline) |
| `flow-check-ir` | 4.4 | backend | crates/hi-mir (stages flow) |
| `cap-strip` | 4.4 | core | crates/hi-core/src/midend.rs |
| `cf-protect` | 4.4 | backend | crates/hi-mir (stages cf-protect) |
| `poly-lift` | 13.1 | domain | crates/hi-domains/src/domains/data_algo.rs::poly (check) |
| `poly-schedule` | 13.1 | domain | crates/hi-domains/src/domains/data_algo.rs::poly (check) |
| `poly-extract` | 13.1 | domain | crates/hi-domains/src/domains/data_algo.rs::poly (transform) |
| `linear-drop-insert` | 13.2 | core | crates/hi-core/src/midend.rs (lifetime-place) |
| `region-reset-place` | 13.2 | backend | crates/hi-mir (stages regions) |
| `fp2-inplace` | 13.2 | core | crates/hi-core/src/midend.rs (inplace-update) |
| `footprint-grade` | 13.2 | domain | crates/hi-domains/src/domains/systems.rs::linmem (check) |
| `field-hotness` | 13.3 | domain | crates/hi-domains/src/domains/systems.rs::datalayout (transform) |
| `aos-to-soa` | 13.3 | domain | crates/hi-domains/src/domains/systems.rs::datalayout (transform) |
| `tagged-repr` | 13.3 | domain | crates/hi-domains/src/domains/systems.rs::datalayout (transform) |
| `prefetch-place` | 13.3 | domain | crates/hi-domains/src/domains/systems.rs::datalayout (transform) |
| `numa-place` | 13.3 | domain | crates/hi-domains/src/domains/systems.rs::datalayout (transform) |
| `zero-copy-lower` | 13.5 | domain | crates/hi-domains/src/domains/systems.rs::netio (transform) |
| `rdma-lower` | 13.5 | none | declined: no supported target can post RDMA queue-pair operations: a queue pair is reached only through a vendor user-space provider (rdma-core's libibverbs with the device's mlx5, efa, bnxt_re… driver, which maps the adapter's doorbell pages and writes work-queue entries in the device's own format); HILANG programs are static and make only the system calls their effects declare, and the uverbs ioctl ABI leaves the work-request layout to each provider, so no RDMA code can be emitted without linking a vendor driver |
| `poll-vs-intr` | 13.5 | domain | crates/hi-domains/src/domains/systems.rs::netio (transform) |
| `nic-offload` | 13.5 | none | declined: no supported target declares a NIC: x86-64, AArch64 and RISC-V Linux programs reach checksum, segmentation and framing offloads only through the kernel's socket stack (ethtool features the administrator sets, not code a program emits), std has no socket effect whose framing could move, and the wasm and bpf targets run on no NIC; a SmartNIC or DPU is programmed through its vendor SDK, which no HILANG target links |
| `hirepair` | 13.7 | domain | crates/hi-domains/src/domains/ml_agents.rs::agentloop (report) |
| `cegis-loop` | 13.7 | domain | crates/hi-domains/src/domains/ml_agents.rs::agentloop (report) |
| `joint-proof-plan` | 13.7 | domain | crates/hi-domains/src/domains/ml_agents.rs::agentloop (check) |
| `rule-evolve` | 13.7 | domain | crates/hi-domains/src/domains/ml_agents.rs::agentloop (check) |
| `verina-suite` | 13.7 | domain | crates/hi-domains/src/domains/ml_agents.rs::agentloop (report) |
| `borrow-check` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (check) |
| `deny-cap-check` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (check) |
| `comptime-eval` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (transform) |
| `dispatch-coherence` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (check) |
| `simd-lower` | 14.3 | backend | crates/hi-mir (stages vectorize, pipeline) |
| `platform-boundary-check` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (check) |
| `generational-ref` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (transform) |
| `region-transfer` | 14.3 | backend | crates/hi-mir (stages regions) |
| `opaque-refine` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (check) |
| `self-opt-jit` | 14.3 | core | crates/hi-core/src/midend.rs (pre-minversion) |
| `component-export` | 14.3 | domain | crates/hi-domains/src/domains/language_core.rs::lang (artifact) |
| `contract-boundary-insert` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `blame-track` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `stream-fuse` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `vector-fuse` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `incr-name` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `ad-lower` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `memory-model-check` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (check) |
| `litmus-gen` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (artifact) |
| `sfi-lower` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `tensor-lower` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (transform) |
| `crdt-law-check` | 15.9 | domain | crates/hi-domains/src/domains/data_algo.rs::fusion (check) |
| `quantum-linear-check` | 15.9 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (check) |
| `sl-check` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (check) |
| `pcc-emit` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (artifact) |
| `tal-check` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (check) |
| `cubical-check` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (check) |
| `nbe-normalize` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (report) |
| `aara-infer` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (report) |
| `absint-precheck` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (report) |
| `symexec` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (artifact) |
| `pmem-check` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (check) |
| `k-sem-gen` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (artifact) |
| `row-subtyping` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (check) |
| `lens-law-check` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (check) |
| `reversible-check` | 16.11 | domain | crates/hi-domains/src/domains/verification.rs::sl (check) |
| `stm-lower` | 17.9 | domain | crates/hi-domains/src/domains/concurrency.rs::ledger (transform) |
| `deterministic-parallel-check` | 17.9 | domain | crates/hi-domains/src/domains/concurrency.rs::ledger (check) |
| `mpst-check` | 17.9 | domain | crates/hi-domains/src/domains/concurrency.rs::ledger (check) |
| `query-typecheck` | 17.9 | domain | crates/hi-domains/src/domains/data_algo.rs::table (check) |
| `hw-lower` | 17.9 | domain | crates/hi-domains/src/domains/hardware.rs::hls (artifact) |
| `zk-circuit-lower` | 17.9 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::zk (artifact) |
| `ivc-lower` | 17.9 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::zk (artifact) |
| `fhe-lower` | 17.9 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::zk (artifact) |
| `mpc-lower` | 17.9 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::zk (artifact) |
| `ledger-check` | 17.9 | domain | crates/hi-domains/src/domains/concurrency.rs::ledger (check) |
| `asset-linear-check` | 17.9 | domain | crates/hi-domains/src/domains/concurrency.rs::ledger (check) |
| `sync-clock-check` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (check) |
| `reactor-schedule` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (report) |
| `intermittent-checkpoint` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (report) |
| `fp-check` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (check) |
| `precision-tune` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (report) |
| `higher-rank-elab` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (report) |
| `guard-check` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (check) |
| `spec-ct-check` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (check) |
| `ml-cost-model` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (report) |
| `gradual-verify` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (report) |
| `isabelle-export` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (artifact) |
| `energy-grade` | 18.9 | domain | crates/hi-domains/src/domains/systems.rs::embedded (report) |
| `locality-infer` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (report) |
| `logical-region-split` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (check) |
| `size-type-infer` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (check) |
| `rank-infer` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (transform) |
| `monitorability-check` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (check) |
| `ltl-monitor-gen` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (transform) |
| `supervisor-lower` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (transform) |
| `dsu-check` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (check) |
| `approx-error-verify` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (check) |
| `qos-monitor-gen` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (transform) |
| `shield-gen` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (transform) |
| `shield-verify` | 19.7 | domain | crates/hi-domains/src/domains/verification.rs::ltl (check) |
| `provenance-emit` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (artifact) |
| `provenance-verify` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (check) |
| `wasm-lower` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (artifact) |
| `ebpf-lower` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (artifact) |
| `record-replay-instrument` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (transform) |
| `anf-convert` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (transform) |
| `cps-convert` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (transform) |
| `closure-convert` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (transform) |
| `defunctionalize` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (transform) |
| `variant-gen` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (transform) |
| `crypto-verify` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (check) |
| `dp-sensitivity-check` | 20.8 | domain | crates/hi-domains/src/domains/language_core.rs::lambda (check) |
| `structured-lower` | 21.5 | domain | crates/hi-domains/src/domains/concurrency.rs::structured (transform) |
| `cancel-check` | 21.5 | domain | crates/hi-domains/src/domains/concurrency.rs::structured (check) |
| `priority-propagate` | 21.5 | domain | crates/hi-domains/src/domains/concurrency.rs::structured (report) |
| `task-local-lower` | 21.5 | domain | crates/hi-domains/src/domains/concurrency.rs::structured (transform) |
| `tla-model-check` | 21.5 | domain | crates/hi-domains/src/domains/concurrency.rs::tla (check) |
| `model-code-refine` | 21.5 | domain | crates/hi-domains/src/domains/concurrency.rs::tla (check) |
| `trace-validate` | 21.5 | domain | crates/hi-domains/src/domains/concurrency.rs::tla (check) |
| `cfi-derive` | 21.5 | domain | crates/hi-domains/src/domains/systems.rs::cfi (report) |
| `cfi-instrument` | 21.5 | domain | crates/hi-domains/src/domains/systems.rs::cfi (transform) |
| `table-schema-infer` | 21.5 | domain | crates/hi-domains/src/domains/data_algo.rs::table (check) |
| `table-op-typecheck` | 21.5 | domain | crates/hi-domains/src/domains/data_algo.rs::table (check) |
| `dataframe-fuse` | 21.5 | domain | crates/hi-domains/src/domains/data_algo.rs::table (transform) |
| `secure-compile-verify` | 22.6 | domain | crates/hi-domains/src/domains/systems.rs::secure (check) |
| `contextual-eq-check` | 22.6 | domain | crates/hi-domains/src/domains/systems.rs::secure (check) |
| `capability-boundary-check` | 22.6 | domain | crates/hi-domains/src/domains/systems.rs::secure (check) |
| `parser-gen` | 22.6 | domain | crates/hi-domains/src/domains/data_algo.rs::format (transform) |
| `parser-inverse-verify` | 22.6 | domain | crates/hi-domains/src/domains/data_algo.rs::format (check) |
| `format-zero-copy` | 22.6 | domain | crates/hi-domains/src/domains/data_algo.rs::format (report) |
| `solve-lower` | 22.6 | domain | crates/hi-domains/src/domains/data_algo.rs::format (transform) |
| `search-grade` | 22.6 | domain | crates/hi-domains/src/domains/data_algo.rs::format (report) |
| `rewrite-termination-check` | 22.6 | domain | crates/hi-domains/src/domains/data_algo.rs::format (check) |
| `rewrite-confluence-check` | 22.6 | domain | crates/hi-domains/src/domains/data_algo.rs::format (check) |
| `device-protocol-check` | 22.6 | domain | crates/hi-domains/src/domains/systems.rs::secure (check) |
| `driver-verify` | 22.6 | domain | crates/hi-domains/src/domains/systems.rs::secure (check) |
| `pbqp-regalloc` | 23.5 | backend | crates/hi-mir (stages regalloc, encode) |
| `scheduler-combinatorial` | 23.5 | domain | crates/hi-domains/src/domains/systems.rs::link (report) |
| `mold-link` | 23.5 | domain | crates/hi-domains/src/domains/systems.rs::link (report) |
| `bisection-link-verify` | 23.5 | domain | crates/hi-domains/src/domains/systems.rs::link (check) |
| `scm-typecheck` | 23.5 | domain | crates/hi-domains/src/domains/ml_agents.rs::causal (check) |
| `causal-do-transform` | 23.5 | domain | crates/hi-domains/src/domains/ml_agents.rs::causal (transform) |
| `counterfactual-check` | 23.5 | domain | crates/hi-domains/src/domains/ml_agents.rs::causal (check) |
| `nn-abstract-verify` | 23.5 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `nn-cegar` | 23.5 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `robustness-grade` | 23.5 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (report) |
| `nn-cert-emit` | 23.5 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (report) |
| `rl-suggest-validate` | 23.5 | domain | crates/hi-domains/src/domains/systems.rs::link (report) |
| `unikernel-lower` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (transform) |
| `sealed-world-verify` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (check) |
| `system-call-erase` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (transform) |
| `image-emit` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (artifact) |
| `bootstrap-ladder` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (report) |
| `boot-provenance` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (check) |
| `feature-typecheck` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (check) |
| `feature-variant-check` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (check) |
| `feature-specialize` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (report) |
| `concurrent-opt-verify` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (report) |
| `weak-mem-refine` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (check) |
| `stateless-model-check` | 24.5 | domain | crates/hi-domains/src/domains/systems.rs::boot (check) |
| `pim-place` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (transform) |
| `pim-codegen` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (artifact) |
| `pim-verify` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (check) |
| `progress-verify` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (check) |
| `incremental-grade` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (report) |
| `dataflow-linear-check` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (check) |
| `metamorphic-check` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (check) |
| `sparse-format-check` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (check) |
| `sparse-lower` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (transform) |
| `sparse-composition` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (report) |
| `density-grade` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (report) |
| `transfer-budget-check` | 25.5 | domain | crates/hi-domains/src/domains/data_algo.rs::pim (check) |
| `tier-place` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (transform) |
| `tier-migrate` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (report) |
| `tier-grade` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (report) |
| `tool-error-analysis` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (report) |
| `validation-suite-gen` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (artifact) |
| `qualification-evidence` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (artifact) |
| `cert-check` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (check) |
| `debug-refine` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (report) |
| `debug-verify` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (check) |
| `ghost-state-emit` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (artifact) |
| `optimized-debug-check` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (report) |
| `tier-budget-check` | 26.4 | domain | crates/hi-domains/src/domains/systems.rs::tier (check) |
| `bdi-plan-check` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (check) |
| `belief-consistency` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (check) |
| `goal-refinement-check` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (check) |
| `plan-selection-verify` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (check) |
| `agent-session-check` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (check) |
| `llm-schema-check` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (check) |
| `constrained-decode-lower` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (artifact) |
| `token-grade` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (report) |
| `kv-cache-plan` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (report) |
| `output-verify` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (transform) |
| `llm-shield-check` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (transform) |
| `prompt-template-typecheck` | 27.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::bdi (check) |
| `p4-parse-verify` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (check) |
| `match-action-verify` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (check) |
| `stateful-packet-verify` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (check) |
| `whole-switch-verify` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (check) |
| `ic-refinement-check` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (check) |
| `monotonicity-infer` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (check) |
| `payment-synth` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (transform) |
| `tie-break-verify` | 28.4 | domain | crates/hi-domains/src/domains/hardware.rs::p4 (check) |
| `repo-graph-build` | 28.4 | domain | crates/hi-domains/src/domains/verification.rs::repo (report) |
| `spec-index` | 28.4 | domain | crates/hi-domains/src/domains/verification.rs::repo (report) |
| `proof-state-retrieve` | 28.4 | domain | crates/hi-domains/src/domains/verification.rs::repo (report) |
| `lsp-verify-loop` | 28.4 | domain | crates/hi-domains/src/domains/verification.rs::repo (report) |
| `deontic-consistency` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (check) |
| `role-mission-check` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (check) |
| `obligation-liveness` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (check) |
| `norm-conflict-check` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (check) |
| `sanction-lower` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (transform) |
| `topology-typecheck` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (check) |
| `qos-solve` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (report) |
| `edge-place` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (artifact) |
| `failover-plan` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (artifact) |
| `shadow-replica-check` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (check) |
| `energy-place` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (artifact) |
| `placement-verify` | 29.3 | domain | crates/hi-domains/src/domains/verification.rs::norms (check) |
| `energy-grade@30.4` | 30.4 | domain | crates/hi-domains/src/domains/concurrency.rs::sched (report) |
| `phase-extract` | 30.4 | domain | crates/hi-domains/src/domains/concurrency.rs::sched (report) |
| `phase-schedule` | 30.4 | domain | crates/hi-domains/src/domains/concurrency.rs::sched (report) |
| `slo-budget` | 30.4 | domain | crates/hi-domains/src/domains/concurrency.rs::sched (check) |
| `temporal-key-check` | 30.4 | domain | crates/hi-domains/src/domains/verification.rs::temporal (check) |
| `bitemporal-nonoverlap` | 30.4 | domain | crates/hi-domains/src/domains/verification.rs::temporal (check) |
| `temporal-query-type` | 30.4 | domain | crates/hi-domains/src/domains/verification.rs::temporal (check) |
| `snapshot-equiv` | 30.4 | domain | crates/hi-domains/src/domains/verification.rs::temporal (check) |
| `linear-drop-verify` | 30.4 | backend | crates/hi-mir (stages reclaim-drop) |
| `region-reset-verify` | 30.4 | backend | crates/hi-mir (stages reclaim-region) |
| `ownership-alignment-check` | 30.4 | backend | crates/hi-mir (stages reclaim-align) |
| `no-implicit-reclaim-check` | 30.4 | backend | crates/hi-mir (stages reclaim-implicit) |
| `proof-state-serialize` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (artifact) |
| `mcts-proof-search` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (report) |
| `tactic-policy-verify` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (check) |
| `proof-replay-verify` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (check) |
| `failed-attempt-reuse` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (report) |
| `declaration-artifact-export` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (artifact) |
| `proof-atom-index` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (report) |
| `axiom-taint-track` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (check) |
| `external-kernel-check` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (check) |
| `zk-cert-check` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (check) |
| `proof-compress-verify` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (report) |
| `provenance-safe-reuse` | 31.3 | domain | crates/hi-domains/src/domains/verification.rs::proof (report) |
| `federated-round-check` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (check) |
| `shared-state-factor-check` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (check) |
| `aggregation-mergeability` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (check) |
| `secagg-lower` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (transform) |
| `ddp-account` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (check) |
| `byzantine-filter-verify` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (check) |
| `verifiable-agg-check` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (check) |
| `dropout-robust-check` | 32.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::federated (check) |
| `qec-code-typecheck` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (check) |
| `syndrome-extract-verify` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (check) |
| `distance-proof-check` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (check) |
| `pauli-frame-lower` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (transform) |
| `magic-state-plan` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (artifact) |
| `decoder-interface-check` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (check) |
| `surface-map` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (artifact) |
| `qft-resource-grade` | 32.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (report) |
| `competitive-type-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `lookahead-grade` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `env-assumption-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `potential-dual-synth` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (report) |
| `prob-competitive-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `lower-bound-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `code-param-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `stripe-typestate-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `repair-plan-verify` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `durability-effect-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `code-select` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (transform) |
| `fault-inject-verify` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `provenance-type-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `forgery-prevent` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `semiring-law-check` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `query-rewrite-verify` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (check) |
| `trace-provenance-lower` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (transform) |
| `lineage-query-plan` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (report) |
| `provenance-store-opt` | 33.4 | domain | crates/hi-domains/src/domains/data_algo.rs::online (report) |
| `codec-law-check` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `compressed-op-verify` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `predicate-pushdown-lower` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (transform) |
| `codec-select` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (transform) |
| `simd-unpack-schedule` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (report) |
| `compressed-layout-grade` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (report) |
| `roundtrip-verify` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `compressed-store-lower` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (transform) |
| `measure-index-check` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `finger-tree-invariant-check` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `structural-sharing-verify` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `persistent-vector-lower` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (transform) |
| `ghost-ownership-check` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `durable-linearizability-check` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `path-copy-grade` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (report) |
| `transient-batch-verify` | 34.3 | domain | crates/hi-domains/src/domains/data_algo.rs::codec (check) |
| `enclave-partition-check` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (check) |
| `ifc-boundary-check` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (check) |
| `attestation-proof-check` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (check) |
| `declassification-verify` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (check) |
| `tee-attest-lower` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (transform) |
| `side-channel-tee-check` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (check) |
| `tee-unify-lower` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (transform) |
| `nested-enclave-check` | 35.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::tee (check) |
| `uniformity-check` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (check) |
| `geometry-type-check` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (check) |
| `shader-ad-type-check` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (check) |
| `barrier-sync-verify` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (check) |
| `warp-divergence-check` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (report) |
| `shader-numeric-check` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (check) |
| `shader-fusion-metamorphic` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (transform) |
| `shader-backend-fuzz` | 35.3 | domain | crates/hi-domains/src/domains/hardware.rs::shader (check) |
| `bitwidth-alloc` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (transform) |
| `overflow-freedom-verify` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (check) |
| `quant-error-bound` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (check) |
| `qnn-verifier-lower` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (artifact) |
| `hw-quant-select` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (report) |
| `classification-preserve-check` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (check) |
| `certified-robust-quant` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (check) |
| `precision-cps-check` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (check) |
| `stage-partition` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (report) |
| `device-place` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (transform) |
| `microbatch-schedule` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (report) |
| `comm-overlap` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (report) |
| `reshard-lower` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (transform) |
| `recompute-place` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (transform) |
| `bubble-bound` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (check) |
| `parallel-plan-verify` | 36.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::quant (check) |
| `wasmfx-lower` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (artifact) |
| `cont-type-check` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (check) |
| `resume-linearity` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (report) |
| `stack-switch-verify` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (report) |
| `wasmfx-runtime-select` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (report) |
| `handler-repr-select` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (report) |
| `multishot-grade-check` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (check) |
| `asmfx-explore` | 37.3 | domain | crates/hi-domains/src/domains/language_core.rs::fx (report) |
| `criticality-level-check` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `rely-guarantee-verify` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `deadline-path-check` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `mode-transition-verify` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `timing-enforcer-verify` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `schedule-carry-lower` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (artifact) |
| `hybrid-sync-refine` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `cert-evidence-gen` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (artifact) |
| `rate-inclusion-check` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `buffer-bound-verify` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `backpressure-lower` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (transform) |
| `clock-calc-check` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `space-bound-check` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `collection-bound-verify` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `stream-composition-check` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `overflow-strategy-verify` | 38.3 | domain | crates/hi-domains/src/domains/concurrency.rs::rt (check) |
| `measure-kernel-typecheck` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (check) |
| `commutative-verify` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (check) |
| `bayesian-sep-verify` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (check) |
| `adev-lower` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (transform) |
| `variable-elim-compile` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (transform) |
| `incremental-density` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (report) |
| `lazy-kc-lower` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (transform) |
| `gradinf-transform` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (transform) |
| `inference-refinement-check` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (check) |
| `coredppl-soundness` | 39.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::ppl (check) |
| `dfg-extract` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (report) |
| `mrrg-build` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (report) |
| `ii-select` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (report) |
| `modulo-schedule` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (report) |
| `pe-place` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (transform) |
| `route-lower` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (artifact) |
| `graph-minor-verify` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (check) |
| `branch-dim-lower` | 40.2 | domain | crates/hi-domains/src/domains/hardware.rs::cgra (transform) |
| `snn-topology-typecheck` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (check) |
| `neuron-dynamics-typecheck` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (check) |
| `snn-ir-build` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (artifact) |
| `core-map` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (report) |
| `crossbar-fit` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (check) |
| `spike-route` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (report) |
| `maxplus-timing` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (report) |
| `neuromorphic-lower` | 41.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::snn (artifact) |
| `hybrid-type-check` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (check) |
| `zero-crossing-verify` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (check) |
| `ode-refine-check` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (check) |
| `clock-domain-verify` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (check) |
| `ams-semantic-check` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (check) |
| `hybrid-codegen` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (transform) |
| `analog-approx-lower` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (artifact) |
| `reachability-verify` | 42.2 | domain | crates/hi-domains/src/domains/hardware.rs::ams (check) |
| `dqc-partition` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (report) |
| `epr-schedule` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (report) |
| `telegate-lower` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (transform) |
| `qubit-lifetime-milp` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (transform) |
| `topology-map` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (report) |
| `network-program-lower` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (artifact) |
| `dqc-verify` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (check) |
| `bell-protocol-check` | 43.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::quantum (check) |
| `protocol-model-typecheck` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (check) |
| `dy-adversary-check` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (check) |
| `ifc-secret-proof` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (check) |
| `equiv-by-typing` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (check) |
| `tamarin-proverif-bridge` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (artifact) |
| `computational-soundness` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (check) |
| `protocol-impl-verify` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (check) |
| `fs-pcs-verify` | 44.3 | domain | crates/hi-domains/src/domains/crypto_quantum.rs::protocol (check) |
| `fairness-contract-check` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (check) |
| `relational-prob-post` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (check) |
| `distribution-fair-verify` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (check) |
| `graphical-fair-check` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (check) |
| `fairness-monitor-gen` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (transform) |
| `sufficient-condition-synth` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (report) |
| `unfairness-explain-gen` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (report) |
| `fair-pipeline-check` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (check) |
| `fairness-grade-report` | 45.3 | domain | crates/hi-domains/src/domains/ml_agents.rs::fair (report) |
| `tool-cap-check` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (check) |
| `action-hole-typecheck` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (check) |
| `flow-separation-check` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (check) |
| `target-admission-verify` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (check) |
| `tool-boundary-mediate` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (transform) |
| `delegation-scope-check` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (check) |
| `atomic-action-verify` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (check) |
| `injection-benchmark-run` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (report) |
| `capability-governance` | 46.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::agent (check) |
| `transaction-effect-check` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (check) |
| `isolation-level-verify` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (check) |
| `serializability-proof` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (check) |
| `weak-iso-transform` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (transform) |
| `separation-iso-verify` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (check) |
| `tla-iso-check` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (check) |
| `blackbox-serial-check` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (check) |
| `iso-hierarchy-reduce` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (report) |
| `conflict-policy-check` | 47.2 | domain | crates/hi-domains/src/domains/concurrency.rs::txn (check) |
| `example-refine-elab` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (report) |
| `sygu-grammar-check` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (check) |
| `hole-constraint-solve` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (transform) |
| `type-example-verify` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (check) |
| `live-bidir-synth` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (transform) |
| `component-sketch-synth` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (transform) |
| `interactive-intent-refine` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (report) |
| `inductive-deductive-verify` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (report) |
| `synthesis-soundness-check` | 48.2 | domain | crates/hi-domains/src/domains/data_algo.rs::synth (report) |
| `shift-metric-typecheck` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `shift-risk-cert` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `lipschitz-compose` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (report) |
| `wasserstein-verify` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `hellinger-cert` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `generative-perturb-verify` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `global-robust-verify` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `certifier-soundness-check` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (check) |
| `shift-grade-report` | 49.2 | domain | crates/hi-domains/src/domains/ml_agents.rs::robust (report) |
| `fault-model-typecheck` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (check) |
| `invariant-synth` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (report) |
| `state-machine-safety` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (check) |
| `linearizability-proof` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (check) |
| `vst-transfer` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (check) |
| `refinement-map-check` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (check) |
| `liveness-proof` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (check) |
| `boundary-assumption-check` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (check) |
| `distributed-extract` | 50.2 | domain | crates/hi-domains/src/domains/concurrency.rs::dist (artifact) |
| `grammar-typecheck` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (check) |
| `parse-total-check` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (check) |
| `intrinsic-parser-verify` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (check) |
| `grammar-equiv-check` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (check) |
| `parser-sound-complete` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (check) |
| `parse-trace-cert` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (artifact) |
| `lr1-validate` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (check) |
| `printer-roundtrip-verify` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (check) |
| `derivative-parser-lower` | 51.2 | domain | crates/hi-domains/src/domains/data_algo.rs::grammar (transform) |
| `time-affine-typecheck` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (check) |
| `hls-schedule-verify` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (check) |
| `sat-validate-hls` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (check) |
| `resource-share-verify` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (check) |
| `device-calc-lower` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (artifact) |
| `rewire-effect-verify` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (check) |
| `fsm-extract` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (transform) |
| `rtl-emit` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (artifact) |
| `hls-correctness-cert` | 52.2 | domain | crates/hi-domains/src/domains/hardware.rs::hls (report) |
