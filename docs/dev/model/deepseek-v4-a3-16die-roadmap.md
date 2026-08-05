# DeepSeek V4 Flash A3 16-Die Serving Roadmap

## 1. Objective

Deliver an end-to-end DeepSeek-v4-Flash inference service on one Ascend A3
server with 8 cards / 16 dies.

Phase 1 is targeted for September 30, 2026 and does not include prefill/decode
(P/D) disaggregation. Its target topology is:

- Attention: DP4 x TP4;
- MoE: EP16;
- LM head: TP4;
- MTP enabled;
- short prefill scheduled with DP;
- context parallelism (CP) for long prefill;
- prefix caching for the heterogeneous DeepSeek V4 KV and compressor-state
  caches.

Phase 2 adds independently configurable P/D workers, cache transfer, and DSpark
speculative decoding.

## 2. Estimation assumptions

The estimates below are engineering person-days, not calendar days. A range such
as `6-10` means six to ten focused days for an engineer already familiar with
PyPTO, Ascend profiling, and the DeepSeek V4 architecture.

The estimates include implementation, code review fixes, unit tests, and basic
NPU validation. They exclude:

- time waiting for shared A3 machines or model artifacts;
- major compiler/runtime defects discovered during 16-rank validation;
- accuracy evaluation requiring a new dataset pipeline;
- production SRE deployment outside this repository;
- full 1M-context qualification in Phase 1.

Cross-repository tasks count the total effort once. The repository summary later
in this document allocates that effort approximately and therefore should not be
added to the task totals a second time.

Recommended staffing for the September 30 target is six to eight engineers in
parallel:

- two to three for PyPTO/pypto-lib distributed kernels;
- two for serving topology, scheduling, and cache management;
- one for weight loading and memory optimization;
- one to two for NPU integration, performance, and stability testing.

## 3. Repository timeline summary

| Timeline | `pypto` | `pypto-lib` | `pypto-serving` | `pypto-dev` / top-level documents |
|---|---|---|---|---|
| **August 4-14: design and baseline** | Validate basic 16-rank communication; validate simultaneous TP4 and EP16 domains; identify compiler/runtime gaps | Design Attention TP4 weight and tensor sharding; inventory EP16 buffers, signals, and expert layout; establish the 8-rank kernel baseline | Design the parallel mesh and rank mapping; change cache-partition semantics to Attention DP ownership; design the heterogeneous cache bundle; restore a stable test baseline; freeze the Phase-1 context range | Study the CANN CP/zig-zag implementation; record topology, cache, and context decisions |
| **August 15-28: 16 ranks and EP16** | Complete 16-rank collective fixes; support concurrent TP4 and EP16 domains; complete communication smoke tests | Implement MoE EP16; resize dispatch/combine, receive, and signal buffers; compile prefill, decode, and MTP for world16 | Remove fixed 8-rank CLI/executor/runner checks; add 16-die startup and tests; implement EP16 expert loading; reduce host-DDR and startup-memory peaks | Continue providing EP/CP references; record 16-rank communication and weight-layout decisions |
| **August 29-September 7: target topology** | Fix communication-domain, signal, and codegen issues found during TP4 integration; validate repeated TP4 -> EP16 -> TP4 communication | Implement Attention TP4 prefill and decode; implement output-projection reduction; connect LM-head TP4 to explicit domains | Schedule over four Attention DP partitions; map each request to one TP4 group; implement TP4 weight packing/upload and cache/request metadata distribution | Publish the target-topology and weight-layout ADRs |
| **September 8-14: MTP and prefix cache** | Fix runtime issues exposed by MTP and prefix-cache integration | Restore prefill/decode MTP under TP4/EP16; support tail recomputation or state restoration after a prefix hit | Implement atomic heterogeneous `PrefixCacheBundle` management for KV, compressed KV, index/scale, and compressor state; add reference counting, LRU, COW, and a dedicated decode scratch pool; verify hit/miss equivalence | Record cache-bundle, boundary restoration, and future transfer-interface decisions |
| **September 15-21: CP4 and prefix stability** | Support the CP all-gather path; fix communication/computation overlap issues | Implement CP4 zig-zag partitioning, SWA 128-token exchange, CSA 4-token overlap, compressed-cache gather/reorder, and conversion to the canonical decode cache layout | Route short prefill to DP and long prefill to CP by threshold; test concurrent prefix sharing, COW, cancellation, preemption, eviction, and memory pressure | Compare the algorithm with the CANN Recipe reference; update CP and cache-layout documentation |
| **September 22-26: performance and stability** | Optimize 16-rank collectives; diagnose deadlocks and runtime stability | Optimize EP16 all-to-all-v and TP4/CP communication; measure MTP acceptance and net benefit | Run the ISL/OSL, concurrency, and prefix-hit matrix; tune DP/CP threshold, batch, and cache capacity; complete at least one 8-hour stability run; report 8-die versus 16-die performance | Consolidate performance analysis and known limitations |
| **September 27-30: release** | Pin and publish the validated PyPTO compiler/runtime revision | Pin the DeepSeek kernel revision and target-topology/CP configuration | Update the pypto-lib submodule; publish the 8-card/16-die deployment configuration, acceptance tests, performance report, rollback procedure, and context/concurrency/CP limits | Publish the final architecture document and Phase-2 P/D and DSpark interface plan |
| **September 30 outcome** | Stable 16-rank execution with multiple communication domains | DP4 x TP4, EP16, LM-head TP4, MTP, and the declared CP4 kernel path | End-to-end 16-die service with heterogeneous prefix caching and short-DP/long-CP routing | Complete architecture decisions, known limitations, and Phase-2 design |

## 4. Repository responsibilities

| Repository | Responsibility in this project |
|---|---|
| `pypto-serving` | CLI/configuration, parallel mesh, scheduling, cache ownership, prefix cache, weight loading, NPU executor/runner, API and end-to-end tests |
| `pypto-serving/pypto-lib` | DeepSeek V4 prefill, decode, MoE, LM-head, MTP and CP kernels |
| `pypto` | DSL/compiler/runtime support for multiple communication domains, 16-rank collectives and resident distributed tensors |
| `pypto-dev` | Read-only reference for CANN Recipe CP metadata, zig-zag partitioning and cache communication; it must not become a runtime dependency |
| `pypto_top_level_documents` | Architecture decisions and cross-project design documents, where required by the project process |

The `pypto-lib` directory is a submodule of `pypto-serving`. Changes must first
land in the pypto-lib repository and then be consumed by updating the submodule
revision in `pypto-serving`.

## 5. Target topology and ownership model

The 16 dies form one model world:

```text
EP16: {0, 1, ..., 15}

Attention DP partition 0 / TP group 0: {0, 1, 2, 3}
Attention DP partition 1 / TP group 1: {4, 5, 6, 7}
Attention DP partition 2 / TP group 2: {8, 9, 10, 11}
Attention DP partition 3 / TP group 3: {12, 13, 14, 15}

LM-head TP4 groups: normally reuse the four Attention TP4 groups
```

A cache partition belongs to an Attention DP partition, not to an EP rank.
Consequently the target has four logical cache partitions. All four TP peers in
one Attention group operate on the same request and on the appropriate shards of
its cache bundle.

The implementation must replace the current implicit equality between world
size, Attention DP size, EP size, cache partition count, and kernel rank count
with an explicit parallel mesh.

## 6. Phase 1 work breakdown

### Epic 0: specification, baseline, and entry gates

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P0.1 | Freeze the 16-die rank map, parallel mesh, cache ownership, supported context lengths and SLO workload | `pypto-serving`: new design document; `pypto_top_level_documents`: optional architecture decision | None | 2-3 | Reviewed topology and cache diagrams; no ambiguous meaning for DP, TP, EP, CP or cache partition |
| P0.2 | Establish the existing 8-rank DP8/EP8 accuracy and performance baseline | `pypto-serving`: DeepSeek tests, benchmark scripts and profiling documentation | P0.1 | 3-5 | Reproducible TTFT, TPOT, throughput, HBM and host-DDR report for MTP on/off |
| P0.3 | Restore a stable unit-test baseline and isolate hanging tests | `pypto-serving`: `tests/test_deepseek_v4.py`, parallel/cache/scheduler tests | None | 2-4 | Selected DeepSeek, parallel and batching suites finish reliably and are green |
| P0.4 | Define staged context targets | `pypto-serving`, `pypto-lib`: configuration limits and test matrix | P0.1 | 1-2 | Phase-1 mandatory context length is explicit; 128K/1M are not implied by model metadata |

Epic 0 total: **8-14 person-days**.

### Epic 1: explicit parallel mesh and 16-rank infrastructure

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P1.1 | Add `DeepSeekV4ParallelMesh` and CLI/config validation for world16, Attention DP4/TP4, EP16 and LM-head TP4 | `pypto-serving`: `config/parallel.py`, `cli/main.py`, engine config | P0.1 | 4-6 | Mesh generates four TP4 groups and one EP16 group; invalid combinations fail at startup |
| P1.2 | Validate and, if necessary, extend multiple simultaneous communication domains | `pypto`: distributed IR, communication-domain materialization, codegen and runtime collectives | P0.1 | 6-12 | One program can execute TP4 collective, EP16 all-to-all-v and TP4 collective repeatedly without signal/domain interference |
| P1.3 | Split the DeepSeek kernel contract into world, Attention DP/TP, EP, LM-head TP and CP dimensions | `pypto-serving`: DeepSeek NPU executor/runner; `pypto-lib`: model configuration | P1.1 | 3-5 | Contract validation no longer assumes `EP_WORLD_SIZE == layout.ranks` |
| P1.4 | Add 16-rank distributed smoke programs and diagnostics | `pypto`, `pypto-lib`, `pypto-serving`: task-submit tests and startup logging | P1.2, P1.3 | 4-7 | Repeated 16-rank compile/start/collective/stop test passes and reports rank-to-device mapping |

Epic 1 total: **17-30 person-days**.

### Epic 2: MoE EP16

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P2.1 | Parameterize DeepSeek V4 MoE for EP16 and 16 local experts per rank | `pypto-lib`: `models/deepseek/v4-flash/config.py`, `moe.py`, routed expert kernels | P1.2, P1.3 | 7-11 | EP16 single-layer output agrees with reference within the quantized tolerance |
| P2.2 | Resize and verify dispatch/combine buffers, route metadata, signals and receive bounds | `pypto-lib`; `pypto` only if runtime limits are found | P2.1 | 5-8 | Adversarial token routing does not overflow buffers or deadlock |
| P2.3 | Support EP16 weight packing and reduce host-memory/startup peaks with rank-local or layer-streamed loading | `pypto-serving`: `model/deepseek/weight_loader.py`, runner weight upload | P1.1 | 5-9 | Each rank receives exactly 16 experts; startup host-DDR peak and load time are recorded and within the deployment budget |
| P2.4 | Add EP16 kernel and full-model tests | `pypto-lib`, `pypto-serving`: unit, NPU and task-submit tests | P2.1-P2.3 | 4-7 | world16, Attention TP1, EP16 generates deterministic expected output with MTP off and on |

Epic 2 total: **21-35 person-days**.

### Epic 3: Attention DP4 x TP4, LM-head TP4, and MTP

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P3.1 | Specify Attention and dense-weight TP4 sharding, collective points and cache layout | `pypto-lib`, `pypto-serving`: design and weight-layout tests | P1.1 | 4-7 | Reviewed tensor-by-tensor layout table, including quantization scales |
| P3.2 | Implement TP4 prefill kernels | `pypto-lib`: projections, attention, output projection, residual/norm and prefill forward | P1.2, P3.1 | 10-16 | TP4 prefill hidden states/logits match the TP1 reference within tolerance |
| P3.3 | Implement TP4 decode kernels | `pypto-lib`: decode attention/forward and TP collectives | P1.2, P3.1 | 10-16 | TP4 decode tokens/logits match TP1 reference and run repeatedly without signal corruption |
| P3.4 | Pack and upload TP4 Attention/dense weights without unnecessary world16 replication | `pypto-serving`: DeepSeek weight loader and resident weight upload | P3.1 | 6-10 | Four unique TP shards are reused by four DP groups; host/HBM layout is verified |
| P3.5 | Change request routing and input metadata from one physical rank to one logical Attention DP partition/TP4 group | `pypto-serving`: scheduler, IPC, serving worker, input builder, runner | P1.1, P3.2, P3.3 | 8-13 | A request assigned to partition N is executed by exactly its four TP ranks and produces one result stream |
| P3.6 | Generalize grouped LM-head TP4 to use the explicit mesh | `pypto-lib`: LM-head/prefill/decode MTP; `pypto-serving`: weight mapping and executor | P1.1, P3.5 | 3-5 | Four independent LM-head TP4 groups operate without cross-group communication |
| P3.7 | Restore and validate MTP1 on DP4/TP4/EP16 | `pypto-lib`: prefill/decode MTP; `pypto-serving`: runner request state, scheduler reservation | P2.4, P3.2-P3.6 | 6-10 | MTP on/off accuracy passes; page-boundary reservation and acceptance metrics are correct |
| P3.8 | Add full target-topology accuracy and performance tests | `pypto-serving`, `pypto-lib` | P3.7 | 6-10 | 16-die target topology passes deterministic, sampling, concurrent and streaming tests |

Epic 3 total: **53-87 person-days**.

### Epic 4: heterogeneous DeepSeek prefix cache

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P4.1 | Define a cache-bundle descriptor and layout fingerprint covering all DeepSeek KV/index/compressor-state groups | `pypto-serving`: memory/cache model and design document | P0.1 | 3-5 | Bundle schema identifies every physical group, token boundary, partition and model/layout version |
| P4.2 | Implement atomic bundle allocation, lookup, publication, reference counting and LRU eviction | `pypto-serving`: `serving/memory/kv_cache.py` and tests | P4.1 | 8-13 | A bundle is either wholly visible or not visible; no partial group hit is possible |
| P4.3 | Integrate bundle lookup/publication with Scheduler and request lifecycle | `pypto-serving`: scheduler, request/IPC structures, async engine | P3.5, P4.2 | 5-8 | Hit, miss, cancellation, preemption and request completion maintain correct references |
| P4.4 | Add device-side immutable sharing, copy-on-write tails and a dedicated decode scratch pool | `pypto-serving`: DeepSeek runner/cache metadata; `pypto-lib` if block-table handling changes | P3.3, P4.2 | 8-13 | Shared pages are never cleared or overwritten; prefill and decode may coexist safely |
| P4.5 | Reconstruct compressor/MTP boundary state after a prefix hit | `pypto-serving`, `pypto-lib`: MTP resume and optional tail recomputation | P3.7, P4.4 | 5-9 | Hit and miss produce identical tokens at 127/128/129 and longer boundaries |
| P4.6 | Add prefix-cache metrics and stress tests | `pypto-serving`: profiling/metrics and task-submit tests | P4.3-P4.5 | 6-10 | Concurrent same-prefix, eviction, cancellation, MTP and memory-pressure tests pass |

Epic 4 total: **35-58 person-days**.

The initial implementation should publish only complete 128-token boundaries.
Arbitrary compressor-remainder boundaries are a later optimization.

### Epic 5: long-prefill context parallelism

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P5.1 | Select the Phase-1 CP topology and define DP/CP switching semantics | `pypto-lib`, `pypto-serving`; `pypto-dev` as a read-only reference | P0.4, P3.1 | 3-5 | CP4 or another single initial degree is selected with a documented cache-output layout |
| P5.2 | Implement CP metadata and zig-zag sequence partitioning | `pypto-lib`: prefill metadata/input construction; `pypto-serving`: long-prefill input builder | P5.1 | 6-10 | Token/position ownership and causal order are correct for uneven and boundary lengths |
| P5.3 | Implement CP communication for SWA, compressor overlap and compressed-cache gathering/reordering | `pypto-lib`; `pypto` if new collective capabilities are needed | P1.2, P5.2 | 15-25 | CP prefill numerical output matches non-CP and no rank misses required context |
| P5.4 | Convert CP output into the canonical DP4/TP4 decode cache bundle | `pypto-lib`, `pypto-serving`: cache metadata and runner | P4.1, P5.3 | 8-13 | Decode can continue after CP prefill without recomputing the prompt or changing cache semantics |
| P5.5 | Route short prefill to DP and long prefill to CP | `pypto-serving`: scheduler, serving worker and configuration | P5.4 | 4-7 | Configurable threshold selects the correct compiled program and respects concurrency limits |
| P5.6 | Benchmark CP degree and threshold; add long-context accuracy tests | `pypto-serving`, `pypto-lib` | P5.5 | 8-13 | Selected CP path shows a material TTFT benefit for the declared context range |

Epic 5 total: **44-73 person-days**.

CP is the largest schedule risk after Attention TP4. The CANN Recipe CP128 path
is an algorithm reference, not a configuration that can be copied directly to a
single 16-die server. Phase 1 should start with one CP degree, preferably CP4,
and a declared context target such as 16K or 32K. CP8/CP16, 128K, and 1M should
be separate performance and qualification milestones.

### Epic 6: service hardening and release

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P6.1 | Complete API, streaming, cancellation, timeout and startup validation on the target topology | `pypto-serving`: server, engine, IPC and CLI tests | P3.8, P4.6 | 3-5 | Completion/chat/streaming and cancellation work under concurrent load |
| P6.2 | Build the standard performance matrix and regression thresholds | `pypto-serving`: benchmark scripts and reports | P3.8, P5.6 | 5-8 | ISL/OSL, concurrency and prefix-hit workloads report TTFT, TPOT and throughput |
| P6.3 | Run mixed short/long, MTP, prefix and memory-pressure stability tests | `pypto-serving`, `pypto-lib`; `pypto` for diagnosed runtime fixes | P4.6, P5.6 | 5-9 | At least one 8-hour run has no deadlock, cache corruption or unbounded memory growth |
| P6.4 | Publish deployment, rollback, profiling and known-limit documentation | `pypto-serving`: `docs/dev/model`; `pypto_top_level_documents` as appropriate | P6.1-P6.3 | 2-4 | A new environment can reproduce startup and the acceptance benchmark |

Epic 6 total: **15-26 person-days**.

## 7. Phase 1 total and schedule interpretation

| Scope | Estimated effort |
|---|---:|
| Epic 0: specification and baseline | 8-14 person-days |
| Epic 1: mesh and 16-rank infrastructure | 17-30 person-days |
| Epic 2: EP16 | 21-35 person-days |
| Epic 3: Attention DP4/TP4 and MTP | 53-87 person-days |
| Epic 4: heterogeneous prefix cache | 35-58 person-days |
| Epic 5: CP prefill | 44-73 person-days |
| Epic 6: hardening and release | 15-26 person-days |
| **Complete Phase 1** | **193-323 person-days** |

The wide range reflects unknowns in Attention TP4 kernel behavior, PyPTO
multi-domain execution, and compressor-state correctness. With six engineers,
the nominal capacity through September 30 is roughly 240 person-days before
meetings, machine contention, and review overhead. The complete scope is
therefore feasible only if the lower/middle estimates hold and work is strongly
parallelized.

The release critical path is:

```text
P0.1 -> P1.1/P1.2 -> P3.1 -> P3.2/P3.3 -> P3.5 -> P3.7 -> P3.8
                                      \-> P4.3/P4.4 -> P4.5/P4.6
                                      \-> P5.3 -> P5.4 -> P5.6
```

Recommended scope-reduction order if a gate slips:

1. retain world16, Attention DP4/TP4, EP16 and LM-head TP4;
2. retain MTP1;
3. retain 128-aligned heterogeneous prefix caching;
4. retain short-prefill DP;
5. restrict CP to one degree and a smaller declared context range;
6. move CP8/CP16 and 128K/1M qualification after the Phase-1 release.

## 8. Phase 1 gates

| Target date | Gate | Required outcome |
|---|---|---|
| August 14 | G0 | Parallel/cache design frozen; existing 8-rank baseline stable |
| August 28 | G1 | world16 + Attention TP1 + EP16 full-model deterministic generation |
| September 7 | G2 | DP4/TP4 + EP16 + LM-head TP4 end to end, initially without MTP |
| September 14 | G3 | MTP restored; basic grouped-prefix hit works |
| September 21 | G4 | Concurrent prefix/eviction stable; minimum CP path works |
| September 26 | G5 | Performance tuning and an 8-hour stability run complete |
| September 30 | Release | Deployment guide, tests, benchmark report and known limits published |

## 9. Phase 2 work breakdown: P/D disaggregation

Phase 1 should keep cache bundles serializable and avoid assuming that prefill
and decode use the same mesh. That reduces, but does not eliminate, the Phase-2
work.

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P7.1 | Add explicit prefill/decode worker roles and independent mesh configurations | `pypto-serving`: CLI, engine, worker lifecycle and deployment config | Phase 1 mesh | 6-10 | P and D processes start independently with different valid topologies |
| P7.2 | Define serializable cache-bundle and speculative-state descriptors | `pypto-serving`: cache/IPC contracts; `pypto_top_level_documents`: protocol ADR | Phase 1 prefix bundle | 6-10 | Descriptor is versioned and independent of Python object identity |
| P7.3 | Implement local-DDR and distributed-DDR/device transfer backends | `pypto-serving`; `pypto` for device/window transport primitives if required | P7.2 | 15-25 | Cache bundle transfers correctly with bandwidth, latency and checksum metrics |
| P7.4 | Convert between different P and D cache/topology layouts | `pypto-lib`, `pypto-serving` | P7.1-P7.3 | A CP/TP prefill cache can be consumed by the selected decode topology |
| P7.5 | Add the P/D router, admission control, backpressure and request state machine | `pypto-serving`: server/engine/scheduler/IPC | P7.1, P7.2 | Load is routed without overrunning P, transfer or D queues |
| P7.6 | Add cancellation, timeout, retry and partial-transfer cleanup | `pypto-serving` | P7.3, P7.5 | Failures do not leak cache ownership or generate duplicate output |
| P7.7 | Add P/D accuracy, performance, saturation and recovery tests | `pypto-serving`, `pypto-lib`, possibly `pypto` | P7.4-P7.6 | Independent P/D configurations pass correctness and show the intended workload benefit |

P/D disaggregation total: **66-105 person-days**.

## 10. Phase 2 work breakdown: DSpark

DSpark is not present in the current production path. It should be implemented
on a general speculative-decoding abstraction rather than as additional MTP
conditionals.

| ID | Task | Repositories and main areas | Depends on | Estimate | Acceptance |
|---|---|---|---|---:|---|
| P8.1 | Replace the MTP boolean contract with a general speculative configuration and interface | `pypto-serving`: runtime config, scheduler, runner and IPC | Phase 1 MTP | 6-10 | MTP1 works through the new interface without regression |
| P8.2 | Implement DSpark draft/verify kernels and weight contract | `pypto-lib`; `pypto-serving`: weight loader/executor | P8.1 | 20-35 | Draft and verifier outputs match the reference algorithm |
| P8.3 | Implement variable proposal reservation, acceptance, commit and rollback | `pypto-serving`: scheduler, cache manager and runner | P8.1, P8.2 | Zero-to-N accepted tokens correctly update all cache groups |
| P8.4 | Preserve sampling correctness and transferable speculative state | `pypto-serving`, `pypto-lib` | P7.2, P8.3 | Greedy and sampling paths are correct across prefix hits and P/D handoff |
| P8.5 | Add acceptance-rate, speedup, memory and stability benchmarks | `pypto-serving` | P8.2-P8.4 | DSpark has a documented net throughput/latency gain on target workloads |

DSpark total: **52-85 person-days**.

Combined Phase 2 estimate: **118-190 person-days**.

## 11. AI-assisted staffing estimate

The estimates above are conventional engineering person-days. When every
engineer works with a capable coding agent such as Codex, the expected reduction
depends strongly on the type of work. An agent accelerates repository search,
mechanical refactoring, test generation, trace aggregation, and documentation,
but it does not remove hardware queue time, collective deadlock investigation,
numerical validation, performance experiments, or engineering review.

For planning, one **paired engineering day** means one engineer working for one
day with one dedicated coding agent. It is not an unattended agent-day.

| Work type | Expected productivity multiplier | Planning notes |
|---|---:|---|
| Design inventory, documentation and configuration | 1.8-2.4x | Repository navigation, tables, configuration validation and documentation are highly agent-friendly |
| Unit tests, fixtures and benchmark automation | 1.6-2.2x | Test scaffolding is faster, while NPU execution and result interpretation remain human-gated |
| Serving scheduler, cache manager, IPC and weight-loader implementation | 1.4-1.8x | Agents help with cross-file changes, but ownership and concurrency correctness still require careful review |
| PyPTO compiler/runtime changes | 1.2-1.5x | IR/codegen changes have wide consequences and require focused compiler expertise |
| Distributed NPU kernels | 1.15-1.4x | Code generation is only a fraction of the work; shape correctness, synchronization and device profiling dominate |
| Numerical, performance and long-duration stability debugging | 1.0-1.25x | True iteration speed is bounded by compilation, model startup, machine allocation and experiment duration |

Applying these multipliers task by task gives the following planning range:

| Scope | Conventional estimate | Engineer + agent estimate |
|---|---:|---:|
| Epic 0: specification and baseline | 8-14 | 5-9 paired days |
| Epic 1: mesh and 16-rank infrastructure | 17-30 | 12-23 paired days |
| Epic 2: EP16 | 21-35 | 16-28 paired days |
| Epic 3: Attention DP4/TP4 and MTP | 53-87 | 40-69 paired days |
| Epic 4: heterogeneous prefix cache | 35-58 | 22-39 paired days |
| Epic 5: CP prefill | 44-73 | 34-60 paired days |
| Epic 6: hardening and release | 15-26 | 11-22 paired days |
| **Complete Phase 1** | **193-323** | **140-250 paired days** |
| P/D disaggregation | 66-105 | 44-76 paired days |
| DSpark | 52-85 | 39-68 paired days |
| **Complete Phase 2** | **118-190** | **83-144 paired days** |

The expected Phase-1 reduction is therefore approximately 20-35%, rather than
50%. The lower end assumes stable PyPTO primitives and prompt access to 16 dies;
the upper end assumes at least one significant kernel/runtime or cache-correctness
problem.

### Calendar interpretation

Nominal paired-day capacity must be discounted for design reviews, integration,
machine contention, meetings, and serial critical-path dependencies. The table
below assumes roughly 70% usable project capacity during the eight working weeks
from early August through September 30.

| Engineers, each with one agent | Nominal eight-week capacity | Usable capacity at 70% | September 30 assessment |
|---:|---:|---:|---|
| 4 | 160 paired days | about 112 | Insufficient for the full Phase-1 scope; CP or advanced prefix work must move |
| 5 | 200 paired days | about 140 | Only the optimistic estimate fits; high schedule risk |
| 6 | 240 paired days | about 168 | Core topology, MTP and prefix cache are plausible; CP scope must be tightly gated |
| 7 | 280 paired days | about 196 | Reasonable target if work is split across kernel, serving/cache and validation streams |
| 8 | 320 paired days | about 224 | Recommended for the full declared scope, although the pessimistic case still requires scope control |

For the full September 30 target, the recommended organization is seven or eight
engineer-agent pairs. Six pairs are sufficient only if CP is limited to one
degree and one declared context range, and if 16-rank PyPTO support does not
require a major redesign. Adding agents without adding engineers does not remove
the need for independent code review, NPU experiment ownership, or simultaneous
access to hardware.

## 12. Approximate effort allocation by repository

### Phase 1

| Repository | Estimated effort | Main contribution |
|---|---:|---|
| `pypto-serving` | 86-137 person-days | Mesh/config, scheduler, cache ownership, prefix bundle, weight loading, runner, API, tests and benchmarks |
| `pypto-lib` | 82-140 person-days | EP16, Attention TP4, LM-head/MTP adaptation, CP kernels and cache-layout conversion |
| `pypto` | 17-34 person-days | Multi-domain and 16-rank compiler/runtime validation and fixes |
| `pypto-dev` | 0 development days; 2-4 analysis days included above | CP algorithm reference only |
| `pypto_top_level_documents` | 2-4 person-days included above | Cross-repository ADRs and architecture diagrams |

### Phase 2

| Repository | Estimated effort | Main contribution |
|---|---:|---|
| `pypto-serving` | 76-119 person-days | P/D orchestration, transfer protocol/backends, speculative scheduler/cache and end-to-end tests |
| `pypto-lib` | 34-57 person-days | Layout conversion and DSpark kernels |
| `pypto` | 8-14 person-days | Transport/runtime additions discovered during integration |
| `pypto_top_level_documents` | 2-4 person-days included above | P/D and speculative-decoding protocol decisions |

## 13. Required acceptance matrix

At minimum, Phase 1 must cover:

| Dimension | Cases |
|---|---|
| Topology | 8-rank compatibility; world16 target topology |
| Generation | greedy, temperature sampling, streaming, stop strings |
| MTP | disabled/enabled; accepted/rejected draft; page-boundary crossing |
| Prefix | miss, hit, concurrent same prefix, different suffix, eviction, cancellation, preemption |
| Boundaries | 127/128/129 and 511/512/513 prompt-token boundaries |
| Context | short DP cases plus the declared long-context CP cases |
| Concurrency | 1, 4, 16, 32, and the supported maximum |
| Stability | mixed short/long requests, memory pressure, repeated server startup, at least one 8-hour run |
| Metrics | TTFT P50/P90/P99, TPOT P50/P90/P99, input/output throughput, MTP acceptance, prefix hit tokens, HBM and host-DDR peaks |

The 16-die release must not be declared complete solely from a short,
single-request deterministic generation test.
