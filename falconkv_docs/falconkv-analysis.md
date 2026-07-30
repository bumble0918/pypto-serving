# FalconKV 四仓改动解析

记录时间：2026-07-30

本文只整理 FalconKV 相关四个 GitHub 分支的代码调研结果。`pypto-serving` 的对比分析暂不写入本文；后续应先将 `pypto-serving` rebase 到最新 `origin/main` 后再单独补充。

## 调研对象

| 仓库 | 分支 | 本次查看 commit | 可访问性 | 角色 |
|---|---|---:|---|---|
| `shaaaaaa/vllm` | `dsa-two-groups` | `205bd417c0819325cd66c3ed446ab025e4d846ff` | 可读 | vLLM 核心调度与 KV cache 分组 |
| `shaaaaaa/vllm-ascend` | `sparse` | `753fab898bcc788e77a55e1707f10f55e088f368` | 可读 | Ascend sparse attention、top-k/remap、KV connector hook |
| `qiuziyan1998/LMCache` | `dev-qzy` | `2be46b3cc9fa32b9b04713910331a0078f249a38` | 可读 | LMCache 协议、元数据、缓存生命周期 |
| `qiuziyan1998/LMCache-Ascend` | `dev-qzy` | `e0e7ffc0264a8a8f7e03dd6e443a40dd34bd0226` | 可读 | Ascend 侧 KV 格式识别与 sparse direct transfer kernel |

公开入口：

- https://github.com/shaaaaaa/vllm/tree/dsa-two-groups
- https://github.com/shaaaaaa/vllm-ascend/tree/sparse
- https://github.com/qiuziyan1998/LMCache/tree/dev-qzy
- https://github.com/qiuziyan1998/LMCache-Ascend/tree/dev-qzy

## 一句话结论

FalconKV 不是一个单独模型，也不是普通 prefix cache。它是一套跨 vLLM、vLLM-Ascend、LMCache、LMCache-Ascend 的 DSA/MLA sparse attention KV cache offload/retrieve 方案：

- DSA indexer KV 小，但必须全历史常驻，用来每步对历史 token 选 top-k。
- MLA latent KV 大，被 offload 到 LMCache、shared CPU cache 或远端 Mooncake。
- Decode 时只把 indexer 选中的 top-k token 对应的 latent KV 行拉回 NPU scratch/paged KV。
- Ascend sparse flash attention 只在这些被选 token 上计算。

目标是降低 Ascend NPU 显存压力，提升长上下文或 PD 分离场景的可服务上下文长度，同时避免每步拉回完整 prefix KV。

## 背景：DSA 为什么适合做 FalconKV

DSA sparse attention 的每层 KV 实际上可拆成两类：

| Cache | 典型内容 | 相对大小 | 生命周期 |
|---|---|---:|---|
| DSA indexer key | `indexer_k`，用于 lightning indexer/top-k 选择 | 小 | 全历史常驻 NPU |
| MLA latent | `k_nope` + `k_pe`，用于最终 attention 计算 | 大 | Prefill 后外置；decode 按 top-k 稀疏取回 |

普通 dense KV cache 复用通常以连续 prefix 或 full chunk 为单位。DSA decode 则不同：每步 query 只需要 top-k 历史 token 的 latent KV。如果外置的是完整 latent，decode 时仍按 selected token 行取回，就能把 H2D/NPU 侧搬运量从“完整前缀”降低到“top-k 子集”。

这就是 FalconKV 的核心：**compute sparsity 已经由 DSA sparse attention 提供；FalconKV 补上 memory sparsity**。

## 四仓具体分工

### 1. `shaaaaaa/vllm: dsa-two-groups`

相对该 fork 的 `main`，本分支约 69 个文件变更，`6880 insertions / 187 deletions`。核心文件集中在：

- `vllm/v1/core/dsa_shared_pool.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/single_type_kv_cache_manager.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/kv_cache_interface.py`
- `vllm/v1/worker/kv_connector_model_runner_mixin.py`
- `vllm/v1/worker/gpu_model_runner.py`
- `vllm/distributed/kv_transfer/kv_connector/utils.py`

主要改动：

1. 增加 DSA two-group KV cache 模式。

   group 0 表示 MLA latent group，通常是 `k_nope + k_pe`。group 1 表示 DSA indexer group，通常是单独的 `indexer_k`。这让 vLLM 的 KV cache manager 不再把 DSA 三元组当成一个统一 paged cache，而是能分别对 latent 和 indexer 做容量、分配和释放策略。

2. 增加 DSA shared bundle pool。

   `dsa_shared_pool.py` 定义了 `DSASharedBlockLayout`、`DSASharedBlockOwner`、`DSASharedBundleAllocator`。设计思路是用一个物理 bundle pool 同时服务 latent 和 indexer 两种不同 page size 的逻辑 pool。bundle 0 被保留，真实分配从 bundle 1 开始，避免 block table padding 与真实 block 冲突。

3. 增加 per-group admission 和 OOM/starvation 诊断。

   `kv_cache_coordinator.py` 不再只看一个全局 block pool，而是按 group 计算所需 block。两组模式下必须每组都能满足分配；shared bundle 模式下把每组需求换算成 bundle 数再判断。

4. 支持 DSA latent scratch 预算。

   根据 `index_topk`、`block_size`、speculative rows 计算 sparse decode scratch blocks。这个 scratch 是 decode 时 materialize selected latent 的目标空间。

5. Scheduler 处理 decode-window commit。

   `scheduler.py` 接收 worker/KV connector 上报的 `completed_decode_window_saves`，用来推进请求侧的 committed frontier。这和 LMCache 的 windowed sparse save 对齐，避免 decode 过程中保存 frontier 和实际可复用 KV 不一致。

6. KV connector lifecycle 更稳健。

   `kv_connector_model_runner_mixin.py` 让 `finalize_kv_connector()` 返回 completed decode-window saves，并确保异常时清理 connector metadata。`KVOutputAggregator` 会合并多个 worker 的 `completed_decode_window_saves`，取每个 request 最大 window_end。

### 2. `shaaaaaa/vllm-ascend: sparse`

相对该 fork 的 `main`，本分支约 161 个文件变更，`34304 insertions / 1362 deletions`。核心文件集中在：

- `vllm_ascend/attention/sfa_v1.py`
- `vllm_ascend/attention/mla_v1.py`
- `vllm_ascend/attention/mtp_dw_diag.py`
- `vllm_ascend/worker/model_runner_v1.py`
- `vllm_ascend/worker/dsa_shared_pool.py`
- `vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py`
- `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_dsa_index_connector.py`
- `vllm_ascend/distributed/kv_transfer/sparse_offload/*`
- `csrc/kernels/prepare_sparse_indices*.cpp`
- `csrc/torch_binding.cpp`

主要改动：

1. 明确 sparse offload 设计。

   `vllm_ascend/distributed/kv_transfer/sparse_offload/DESIGN.md` 写明目标：GLM5.1 / GlmMoeDsa 上，prefill 后 offload MLA latent KV 到 LMCache；decode 时 DSA indexer 选择 top-k 历史 token，只把这些 selected token 的 latent 拉回 scratch，再跑 sparse attention。

2. DSA indexer 与 latent 解耦。

   `mooncake_dsa_index_connector.py` 说明 two-group 模式下：

   - group 0 = latent，通常交给 LMCache。
   - group 1 = indexer key，使用 Mooncake NPU-to-NPU block transport，常驻 decoder NPU。

   它只注册 layer name 含 `indexer` 的 KV cache，且 `get_num_new_matched_tokens()` 返回 0，避免 indexer 独自决定 prefix 命中。

3. Sparse offload manager。

   `sparse_offload/offload_manager.py` 负责：

   - 管理 scratch pool 和 LMCache load buffer。
   - 将 prefill latent 存入 backend。
   - decode 时把 top-k 拆成 prefill 来源和 decode 来源。
   - 构建 compact `sparse_indices`、`dest_slot`、`scratch_block_table`、`seq_lens_kv`。
   - 让 `npu_sparse_flash_attention` 读 scratch 而不是完整 paged latent。

4. top-k sparse indices 准备和 remap kernel。

   新增 `prepare_sparse_indices.cpp`、`prepare_sparse_indices_legacy.cpp`、`prepare_sparse_indices_staged.cpp`，commit message 显示经历了 staged union、bitmap union、sharded dedup、MTP sparse prepare 等优化。目标是把 indexer 的 top-k 输出变成 attention/kernel 和 LMCache retrieve 都能消费的紧凑格式。

5. staged SFA graph。

   分支大量引入 staged SFA graph 相关逻辑，目标是在 LMCache retrieve split、MTP 固定宽度、内部 DP 等场景下仍能进行 ACL graph capture/replay，减少 decode host overhead。

6. 与 LMCache 的 delayed decode-window commits 对齐。

   commit 中有 `feat(lmcache): configure delayed decode-window commits`、`Use committed LMCache window for sparse remap` 等，说明 vLLM-Ascend 侧会尊重 LMCache 已提交窗口，而不是盲目使用当前 speculative frontier。

### 3. `qiuziyan1998/LMCache: dev-qzy`

这个分支相对公开 upstream 历史不是简单三点 diff；但 commit 和代码显示核心主题非常集中：

- sparse retrieve
- DSA two groups
- decode-window save/commit frontier
- shared CPU cache
- prepared sparse source
- Mooncake page-first multi-buffer
- NUMA interleave

关键文件：

- `lmcache/integration/vllm/vllm_v1_adapter.py`
- `lmcache/v1/cache_engine.py`
- `lmcache/v1/config.py`
- `lmcache/v1/memory_management.py`
- `lmcache/v1/gpu_connector/sparse.py`
- `lmcache/v1/storage_backend/connector/mooncakestore_connector.py`
- `lmcache/v1/mooncake_layout.py`
- `tests/v1/test_sparse_decode_warm_cold_transitions.py`
- `tests/v1/test_vllm_layerwise_wait_for_save.py`
- `tests/v1/test_mla_dsa_two_groups.py`

主要改动：

1. 新增 `dsa_two_groups` 配置。

   配置层新增 `dsa_two_groups`，表示 DSA latent 和 indexer 分成两个 KV group。旧的 `save_indexer_only_first_rank` 被标注为 deprecated compatibility，two-group 模式下 indexer 的 rank policy 跟随 `save_only_first_rank`。

2. 新增 `KV_DSA_INDEX_FMT`。

   `MemoryFormat` 增加 `KV_DSA_INDEX_FMT`，用于表示 two-group DSA indexer-only cache，逻辑布局是单平面：

   ```text
   [indexer plane: N * dsaH]
   ```

   与 MLA latent 的两平面 `[k_nope | k_pe]` 区分开。

3. Prepared sparse source。

   `lmcache/v1/gpu_connector/sparse.py` 增加：

   - `PreparedSparseSourceLayer`
   - `PreparedSparseSource`
   - `build_prepared_sparse_source(...)`

   它把每层 CPU chunk tensor 和 NPU pointer table 封装成 request-owned immutable metadata。warm path 可以复用这些 metadata，避免每步重复查 key、重建 pointer table、重新做 coverage validation。

4. Worker retrieve state。

   `vllm_v1_adapter.py` 中增加大量 sparse decode state 管理，包括：

   - `is_sparse_decode`
   - `sparse_warm_ref`
   - `prepared_sparse_sources`
   - `target_slot_mapping`
   - `selected_token_counts`
   - `_sparse_retrieve_kwargs`
   - `_sparse_retrieve_state_guard`
   - `_prepared_sparse_source`
   - `_refresh_prepared_sparse_sources`

   这些是 vLLM 侧 selected top-k payload 和 LMCache retrieve/gpu connector 之间的协议粘合层。

5. Windowed sparse save。

   分支处理 decode window save、committed frontier、windowed sparse layerwise save 等问题。目的不是每个 decode token 都立即全量保存，而是按窗口提交，并让 scheduler 只相信已经完成的 window。

6. Shared CPU cache request lease。

   `cache_engine.py` 增加 `register_shared_cpu_sparse_request()`、`release_shared_cpu_sparse_request()` 等。它让 retrieved/shared CPU memory objects 在一个 live request 生命周期内保持有效，避免 sparse decode warm path 中对象被提前释放或回收。

7. Mooncake page-first multi-buffer。

   `mooncakestore_connector.py` 增加 page-first multi-buffer 能力，用于优化 Mooncake 后端按 page/chunk 批量传输，减少多层多 chunk 的传输开销。

### 4. `qiuziyan1998/LMCache-Ascend: dev-qzy`

相对该 fork 的 `main`，本分支约 43 个文件变更，`21521 insertions / 802 deletions`。核心文件集中在：

- `lmcache_ascend/v1/kv_format.py`
- `lmcache_ascend/v1/npu_connector/npu_connectors.py`
- `lmcache_ascend/v1/npu_connector/utils.py`
- `lmcache_ascend/v1/cache_engine.py`
- `csrc/mem_kernels.cpp`
- `csrc/mem_kernels.h`
- `csrc/pybind.cpp`
- `csrc/utils.cpp`
- `csrc/common/mem_alloc.cpp`
- `benchmark/v1/kv_transfer/*`
- `tests/v1/test_mla_dsa_two_groups.py`
- `tests/v1/test_sparse_mla_dsa_kv_roundtrip.py`
- `tests/v1/test_prepared_sparse_retrieve.py`
- `tests/v1/test_shared_cpu_sparse_collective.py`

主要改动：

1. KV format 扩展。

   `KVCacheFormat` 增加：

   - `DSA_KV`：legacy bundled path，`(k_cache, v_cache, dsa_k_cache)`。
   - `MLA_LATENT`：two-group latent，`(k_nope, k_pe)`。
   - `DSA_INDEX`：two-group indexer，`(indexer_k,)`。

   `kv_group` property 中 `DSA_INDEX` 对应 group 1，其余默认 group 0。

2. Ascend sparse direct transfer kernel。

   C++/pybind 暴露了多组新 API：

   - `sparse_mla_dsa_batched_direct_kv_transfer`
   - `sparse_mla_dsa_batched_direct_kv_transfer_fast`
   - `sparse_mla_dsa_batched_direct_kv_transfer_prepared`
   - `dense_mla_dsa_batched_direct_kv_transfer`
   - `dense_mla_dsa_batched_direct_kv_transfer_fast`

   这些 kernel 的目标是直接从 CPU pinned/shared chunks 按 `selected_token_idx` scatter 到 NPU paged KV 或 scratch，不再先拉完整 dense staging tensor。

3. 支持 `selected_token_counts`。

   MTP 或 batched sparse retrieve 中，一个 payload row 可能有固定 row width 但实际 valid token 数较少。`selected_token_counts` 用于告诉 kernel 每行真实 selected 数，避免拷贝 padding 或越界。

4. Prepared warm path。

   `npu_connectors.py` 有 `_batched_to_gpu_head_token_wise_prepared()` 和 `_run_prepared_sparse_direct_kv_transfer_layer()`。它消费 LMCache core 的 `PreparedSparseSource`，只带本步动态参数：slot mapping、selected token、counts。source chunk pointer table 已经提前准备好。

5. Destination plan cache。

   `_get_or_create_sparse_destination_plan()` 缓存 destination side 的 per-layer native state，避免热路径重复解析 vLLM KV cache layout。

6. NUMA/interleave allocation。

   `csrc/common/mem_alloc.cpp` 增加 NUMA pinned allocation 和 scoped interleave policy。配合 shared CPU cache，目标是让 CPU slab 在多 NUMA 节点上更合理分布，提升 CPU-to-NPU/Mooncake 传输带宽。

## 端到端链路

### Prefill

1. vLLM 根据模型和环境开关进入 DSA two-group mode。
2. KV cache 被拆成两个 group：
   - group 0：MLA latent。
   - group 1：DSA indexer。
3. vLLM scheduler / KV cache coordinator 分别给两组分配 block，或通过 DSA shared bundle pool 映射到共享物理 bundle。
4. vLLM-Ascend SFA/MLA attention 在 prefill 时产生 latent 和 indexer cache。
5. indexer cache 常驻 NPU，用于未来 decode 的 top-k 选择。
6. latent cache 通过 LMCache connector layerwise store 写入 LMCache 后端。
7. LMCache 记录 group、layer、chunk、token range、request id、decode window 等 metadata。

### Decode

1. vLLM 调度 decode step。
2. Ascend DSA indexer 使用常驻 indexer key 对历史 token 打分，产出 `topk_indices`。
3. vLLM-Ascend 将 `topk_indices` 变换为 FalconKV/LMCache 所需 payload：
   - `selected_token_ids`
   - `target_slot_mapping`
   - `selected_token_counts`
   - `token_start_index`
   - request rows / payload event
4. LMCache connector 判断该请求是 sparse decode，并构造 sparse retrieve kwargs。
5. 如果 warm path 可用，直接复用 `PreparedSparseSource`。
6. LMCache-Ascend 调用 prepared sparse direct transfer kernel：
   - source：CPU pinned/shared/Mooncake-resolved chunks。
   - index：selected token ids。
   - destination：NPU scratch/paged KV target slots。
7. vLLM-Ascend 将 scratch/paged KV 与 compact `sparse_indices`、`scratch_block_table` 交给 `npu_sparse_flash_attention`。
8. Decode 生成新 token。
9. LMCache windowed sparse save 异步/延迟保存 decode 新增 KV，并在完成后上报 `completed_decode_window_saves`。
10. vLLM scheduler 推进 committed frontier，后续 sparse remap/retrieve 只能依赖已提交窗口。

## 关键数据结构和接口

### vLLM 侧

- `DSASharedBlockLayout`
- `DSASharedBundleAllocator`
- `dsa_scratch_blocks_for_topk(index_topk, block_size, num_rows)`
- `KVCacheConfig.num_blocks_per_group`
- `KVCacheConfig.dsa_index_topk`
- `completed_decode_window_saves`

### vLLM-Ascend 侧

- `SparseOffloadConfig`
- `GatherPlan`
- `build_gather_plan(topk_indices, prompt_lens, block_size, scratch_blocks_per_req)`
- `SparseLatentOffloadManager`
- `MooncakeDSAIndexConnector`
- staged SFA graph key/route/capture state

### LMCache 侧

- `dsa_two_groups`
- `MemoryFormat.KV_DSA_INDEX_FMT`
- `PreparedSparseSource`
- `PreparedSparseSourceLayer`
- `WorkerRetrieveState.prepared_sparse_sources`
- `register_shared_cpu_sparse_request`
- `release_shared_cpu_sparse_request`
- `mooncake_page_first_multi_buffer`

### LMCache-Ascend 侧

- `KVCacheFormat.MLA_LATENT`
- `KVCacheFormat.DSA_INDEX`
- `sparse_mla_dsa_batched_direct_kv_transfer`
- `sparse_mla_dsa_batched_direct_kv_transfer_fast`
- `sparse_mla_dsa_batched_direct_kv_transfer_prepared`
- `selected_token_counts`
- sparse destination plan cache

## 开关和配置线索

调研中看到的相关环境变量/配置包括：

- `VLLM_ASCEND_DSA_UNBUNDLE=1`
- `VLLM_ASCEND_DSA_TWO_GROUPS=1`
- `VLLM_ASCEND_DSA_SHARED_POOL=1`
- `VLLM_ASCEND_DSA_SHRINK_LATENT`
- `VLLM_ASCEND_ENABLE_DSA_LATENT_OFFLOAD`
- `VLLM_ASCEND_DSA_OFFLOAD_FREE_PAGED`
- `VLLM_ASCEND_SFA_STAGED_GRAPH`
- `VLLM_ASCEND_MTP_DW_DIAG`
- `LMCACHE_ENABLE_SPARSE_ATTENTION=true`
- `LMCACHE_USE_LAYERWISE=true`
- `LMCACHE_CHUNK_SIZE=256`
- `LMCACHE_DECODE_WINDOW_SAVE_WINDOW_SIZE`
- `LMCACHE_EXTRA_CONFIG` 中的 `dsa_two_groups`、`mooncake_page_first_multi_buffer` 等

## 与传统 KV cache / prefix cache 的差异

| 维度 | 传统 prefix cache / dense offload | FalconKV |
|---|---|---|
| 命中单位 | 连续 prefix block/chunk | 仍缓存 prefix/chunk，但 decode retrieve 可按 selected token 行 |
| Decode 搬运 | 常见是完整命中段或完整 chunk | 只搬 DSA top-k 选中的 latent rows |
| 常驻 NPU 数据 | 通常完整 KV cache | DSA indexer 常驻，latent 可外置 |
| Attention 输入 | 完整历史或 paged KV | compact scratch + remapped sparse indices |
| 调度需求 | 单一 block pool 多数足够 | 需要 latent/indexer 分组、scratch、decode-window frontier |
| 存储协议 | key -> chunk tensor | key/group/layer/chunk + sparse selected metadata + prepared source |
| Ascend kernel | dense H2D/staging 或普通 paged attention | sparse direct transfer + SFA sparse attention |

## 与 `pypto-serving` 后续对比建议

先不要基于当前 `pypto-serving` checkout 下结论。后续 rebase 到最新 `origin/main` 后，建议按以下问题对比：

1. KV cache 是否已有多 group 抽象。
   - 是否能区分 latent/indexer 两类 cache。
   - 是否支持每组独立 block pool 或 shared bundle pool。

2. Scheduler 是否能处理 sparse decode 的外部 KV 命中。
   - 是否有 request-level `is_sparse_decode`。
   - 是否有 committed frontier / decode window completion。
   - 是否能避免把未完成保存的 decode KV 当作可复用。

3. 模型 kernel 是否能暴露 DSA top-k。
   - 是否能从 attention/indexer 得到 selected token ids。
   - 是否能构造 target slot mapping。
   - 是否支持 MTP row-wise `selected_token_counts`。

4. KV transfer 是否有按行 sparse gather/scatter。
   - 是否已有 CPU/NPU direct transfer kernel。
   - 是否能从 host/shared memory 直接 scatter 到 NPU scratch/paged KV。
   - 是否依赖 full dense staging。

5. 外置存储协议。
   - 是否有 LMCache/Mooncake 类后端。
   - 是否支持 layerwise store/load。
   - 是否能维护 prepared source metadata 和 pointer table。

6. 显存收益路径。
   - 是否只是减少调度并发，还是真的释放/不分配 full latent paged KV。
   - 是否仍保留 indexer 常驻。
   - scratch/pool 预算是否从 KV budget 中扣除，避免 scheduler OOM。

## 待确认问题

1. 四个分支是否有共同推荐的启动命令和环境变量组合。
2. `vllm-ascend/sparse` 中 DESIGN.md 有些早期设计被后续 UPDATE 覆盖，最终生产路径应以代码和最新 commit 为准。
3. decode-generated latent 的最终策略需要确认：部分文档写 v1 不 offload decode tokens，后续 commit 又引入 decode-window save。实际行为要以目标分支运行配置为准。
4. FalconKV 名称在代码中不是统一命名空间；更多以 `dsa_two_groups`、`sparse_offload`、`prepared_sparse_source`、`decode_window`、`shared_cpu_cache` 等功能名出现。

## 本地临时 checkout

本次调研用到的本地临时目录：

- `/tmp/falconkv_vllm_dsa`
- `/tmp/falconkv_vllm_ascend_sparse`
- `/tmp/falconkv_LMCache_qzy`
- `/tmp/falconkv_LMCache_Ascend_qzy`

这些目录仅用于本次阅读，不应作为长期记录来源；长期记录以本文和远端 commit 为准。

## 实际落地模型与效果证据

### 明确指向的 FalconKV 目标模型

四个分支里最明确的 FalconKV/DSA latent offload 落地目标是：

- GLM5.1 / GLM-5.1-w4a8。
- HF/model architecture 名称：`GlmMoeDsaForCausalLM`。
- config/model_type 线索：`glm_moe_dsa`。
- DSA 标记：HF config 中存在 `index_topk`。
- GLM5.1 参数线索：`kv_lora_rank=512`、`qk_rope_head_dim=64`、`index_topk=2048`、`num_hidden_layers=78`。

证据来自 `vllm_ascend/distributed/kv_transfer/sparse_offload/DESIGN.md`、`RUNBOOK.md`、`INDEXER.md` 和 `runner_integration.py`。这些文件都把 feature 描述成 “DSA latent KV offload for GLM5.1 on Ascend NPU”，runbook 标题也是 “single card, GLM-5.1-w4a8”。

### DeepSeek-V3.2 的关系

代码里也有大量 DeepSeek-V3.2 / `DeepseekV32Indexer` / DSA 线索：

- vLLM fork 和 vLLM-Ascend fork 都包含 DeepSeek-V3.2 sparse attention/indexer 相关适配。
- vLLM-Ascend 官方教程 `docs/source/tutorials/models/DeepSeek-V3.2.md` 给了 DeepSeek-V3.2-W8A8 的部署、精度和性能示例。
- LMCache-Ascend 的 `KVCacheFormat.DSA_KV` 注释写的是 “DeepSeek V3.2 sparse models”。

但要区分：DeepSeek-V3.2 是 DSA/sparse attention 的通用支持背景；FalconKV 这套“latent 外置 + sparse retrieve”文档里的 bring-up 主目标写的是 GLM5.1/GlmMoeDsa。仓库里没有看到已经公开宣称 DeepSeek-V3.2 端到端 FalconKV offload 完成的证据。

### 代码/文档里看到的阶段性效果

能看到的效果证据主要是工程 bring-up 和内部 checkpoint，不是完整正式 benchmark 报告：

1. `RUNBOOK.md` 记录：
   - Stage 1：prefill 存 LMCache mock + decode gather 进 scratch + A1 remap + kernel redirect。
   - 状态：NPU 验证 `parity=0`。
   - 当前内存态仍是 Stage 1：paged latent 还在，还没真正省显存。
   - Stage2-B 池路径已接线但待复跑 parity。
   - Stage2-B 省显存/释放 prefill latent 仍标为进行中。

2. `INTEGRATION.md` 记录 two-group mode 硬件验证：
   - `VLLM_ASCEND_DSA_UNBUNDLE=1` + `VLLM_ASCEND_DSA_TWO_GROUPS=1`，无 LMCache。
   - `Per-group KV block pools: 2 pools x 12976 blocks each`。
   - `GPU KV cache 1,660,928 tokens`，`concurrency 50.69x`。
   - `TPOT 22.36`，base `22.5`，seed-0 输出 token-identical。
   - 真正 memory saving 的下一步是缩小 latent pool：`N_l < N_i`，需要 per-group `num_blocks`。

3. 同一组文档给了预期内存收益：
   - baseline 示例：`Available KV cache memory: 17.24 GiB` / `GPU KV cache size: 1,643,264 tokens`。
   - 释放 prefill latent 后预期 `GPU KV cache size` 应明显变大。
   - 估算每 token paged 成本从 latent+indexer 约 `704` 降到只剩 indexer 约 `128`，因此预期 `FREE_PAGED=1` 后容量约 5.5x 增长。
   - 这是设计/待验证预期，不是已完成结果。

4. `STAGED_SFA_GRAPH_PRODUCTION.md` 记录 staged graph 后续路径的性能 checkpoint：
   - TP2 八层测试模型上，exact batch 1/2/4 的 steady throughput 是 56/94/144 tok/s with LMCache。
   - 绕过 `start_load_kv`/`wait_for_layer_load` 后是 72/124/184 tok/s。
   - LMCache 路径相对 bypass 有稳定 22-24% gap。
   - singleton no-profiler TPOT 约 120 ms average，峰值观察 108 ms；早期 two-wrapper 约 170 ms，无 staged graph capture 约 326 ms。
   - 文档同时强调这还不是 release boundary，batch-2/4 replay trace、TP8/full-model requalification、failure/resource bound 等仍是 open。

5. LMCache-Ascend 有 sparse retrieve 微基准脚本：
   - `benchmark_count_aware_sparse_retrieve.py`：默认 `num_tokens=18880`、`row_width=4096`、`valid_count=2048`、`num_layers=8`。
   - `benchmark_sparse_locality.py`：默认 `num_tokens=18880`、`num_selected=2048`、`num_layers=8`，比较 source/destination contiguous/scattered。
   - 仓库里没有看到随代码提交的 benchmark 结果文件；这些脚本证明已有测量工具，不证明公开落地效果。

### 小结

从代码和文档看，FalconKV 当前实际落地点是 GLM5.1/GlmMoeDsa on Ascend NPU，且已有单卡/TP2 阶段性硬件验证。已验证内容偏路径正确性和阶段性能：parity、two-group block pool、输出一致、部分 staged graph 性能 checkpoint。

真正代表 FalconKV 核心价值的“释放 prefill latent 后显存容量显著增长 / 长上下文并发提升”的端到端结果，在仓库文档里还没有作为完成结果出现；目前更多是 runbook 里的预期和待验证项。
