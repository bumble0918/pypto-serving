# FalconKV vs PyPTO Serving 当前方案对比

更新时间：2026-07-29

## 0. 版本与范围

### FalconKV 侧

本对比基于前一份分析文档 `docs/falconkv-analysis.md` 中的四个分支：

| 仓库 | 分支 | 本地 checkout | 观察到的 HEAD |
| --- | --- | --- | --- |
| `shaaaaaa/vllm` | `dsa-two-groups` | `/tmp/falconkv_vllm_dsa` | `205bd417c0819325cd66c3ed446ab025e4d846ff` |
| `shaaaaaa/vllm-ascend` | `sparse` | `/tmp/falconkv_vllm_ascend_sparse` | `753fab898bcc788e77a55e1707f10f55e088f368` |
| `qiuziyan1998/LMCache` | `dev-qzy` | `/tmp/falconkv_LMCache_qzy` | `2be46b3cc9fa32b9b04713910331a0078f249a38` |
| `qiuziyan1998/LMCache-Ascend` | `dev-qzy` | `/tmp/falconkv_LMCache_Ascend_qzy` | `e0e7ffc0264a8a8f7e03dd6e443a40dd34bd0226` |

### PyPTO Serving 侧

`../pypto-serving` 已先更新到 `origin/main`：

| 项 | 状态 |
| --- | --- |
| 仓库路径 | `/data/zhengzuohe/workspace/pypto-serving` |
| 分支 | `main` |
| 当前 HEAD | `18c7284fe67c94ce1853a049e153f30c60e20d06` |
| git 状态 | 主仓 `main...origin/main`；`pypto-lib` 子模块显示 `M pypto-lib` |

说明：`pypto-lib` 子模块的 modified 状态不是本次 rebase/分析引入的，本文不 reset、不覆盖它；对 PyPTO 的判断主要来自 `pypto-serving` 当前 HEAD 的 serving/runner/scheduler 代码，以及它对 `pypto-lib` kernel 的显式调用契约。

## 1. 一句话结论

FalconKV 的核心是给 vLLM/LMCache/Ascend 打通一条“prefill 将长上下文 latent KV 外置，decode 时用 DSA indexer 选出 top-k 历史 token，再只把这些 sparse latent KV 取回 NPU 做注意力”的内存稀疏链路。

PyPTO Serving 当前 DeepSeek V4 方案也有稀疏注意力和压缩 KV，但它是 worker 本地 HBM resident 的多组 cache：`ori/cmp/idx/*state` 都由 runner 在 NPU 上预分配，scheduler 只负责发放组内物理 block，decode kernel 直接从这些常驻池里按表索引读取。它没有 LMCache/Mooncake offload/retrieve，也没有 prefill/decode 分离实例之间的 KV 传递。

因此两者不是“同一种 sparse attention 的不同实现”那么简单。更准确地说：

- PyPTO 已经实现了 DeepSeek V4 模型内的计算稀疏/压缩 cache resident 执行。
- FalconKV 额外解决的是长上下文显存压力：把大头历史 latent KV 放到外部存储，只在 decode 需要时稀疏搬回。
- 如果要把 FalconKV 思路迁移到 PyPTO，难点不在“有无 sparse attention kernel”这一层，而在 cache 生命周期、外部 KV 编址、异步取回、scratch buffer、调度器阶段语义和 kernel 参数契约。

## 2. FalconKV 做了什么

FalconKV 四个仓拼起来是一条完整链路。

### 2.1 vLLM fork：给调度器和 KV connector 增加 DSA two-groups 语义

`shaaaaaa/vllm:dsa-two-groups` 的主要工作在 vLLM V1 cache/scheduler/connector 边界：

- 新增 `vllm/v1/core/dsa_shared_pool.py`，抽象 DSA shared block layout、bundle allocator、scratch block 计算。
- 将 KV cache 拆成两组：
  - group 0：MLA latent KV，也就是真正占显存的大头。
  - group 1：DSA indexer KV，用于 decode 时检索/选择历史 token。
- scheduler 支持 decode window save 生命周期，例如 `completed_decode_window_saves` 一类状态，用来把刚 decode 出来的窗口持续写回外部 KV。
- connector mixin 能把 decode/prefill 中的保存、加载、indexer 传输等事件串起来。

这层本质上不是 Ascend kernel 实现，而是把 vLLM 原本相对统一的 KV block 管理扩展成“一个请求有多个不同生命周期的 cache group”。

### 2.2 vLLM-Ascend fork：把 two-groups 接到 Ascend sparse offload 和 kernel

`shaaaaaa/vllm-ascend:sparse` 是 FalconKV 在 Ascend 运行时上的主要集成：

- `vllm_ascend/distributed/kv_transfer/sparse_offload/*` 实现 sparse offload manager、source/destination plan、scratch/load buffer 管理。
- `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_dsa_index_connector.py` 负责 DSA indexer 的 P->D 传递。
- `vllm_ascend/attention/sfa_v1.py`、`mla_v1.py`、`mtp_dw_diag.py` 等把 sparse attention/MLA/MTP decode 接入模型运行。
- `csrc/kernels/prepare_sparse_indices*.cpp`、`csrc/torch_binding.cpp` 增加 sparse indices 准备相关原生算子。

该分支自己的 `sparse_offload/DESIGN.md` 对目标说得很直接：prefill 对每个 token 保存 MLA latent KV 到 LMCache；decode 阶段 DSA indexer 选择 top-k 历史 token；只从 LMCache 取回这些 latent KV，放入 scratch/load buffer，再执行 sparse attention。indexer KV 不外置，常驻或通过 Mooncake 在 P/D 之间传递。

### 2.3 LMCache fork：让外部 KV 系统理解 DSA sparse source

`qiuziyan1998/LMCache:dev-qzy` 的修改把 LMCache 从“前缀/整段 KV 缓存”扩成能服务 sparse decode：

- 配置和格式层增加 `dsa_two_groups`、`MemoryFormat.KV_DSA_INDEX_FMT`。
- `lmcache/integration/vllm/vllm_v1_adapter.py` 增加 sparse retrieve 状态：
  - `is_sparse_decode`
  - `prepared_sparse_sources`
  - `target_slot_mapping`
  - `selected_token_counts`
  - `_sparse_retrieve_kwargs`
  - `_prepared_sparse_source`
- `cache_engine.py` 增加 `PreparedSparseSource` / `PreparedSparseSourceLayer` 构建与复用。
- 增加 windowed sparse save / committed frontier，避免 decode 过程重复或遗漏写回。
- Mooncake connector 改成 page-first / multi-buffer 形式，便于按选中 token 分散读取。

它的角色是外置 KV 数据平面：保存 latent、按 sparse plan 准备 source、把选中的 token rows 喂给 Ascend connector。

### 2.4 LMCache-Ascend fork：把 sparse retrieve 真正落到 NPU 拷贝 kernel

`qiuziyan1998/LMCache-Ascend:dev-qzy` 负责 Ascend 侧的数据搬运格式和 kernel：

- `KVCacheFormat` 增加/使用 `DSA_KV`、`MLA_LATENT`、`DSA_INDEX`。
- `DSA_INDEX` 被标记为 group 1；latent 是 group 0。
- C++/pybind 增加：
  - `sparse_mla_dsa_batched_direct_kv_transfer`
  - `sparse_mla_dsa_batched_direct_kv_transfer_fast`
  - `sparse_mla_dsa_batched_direct_kv_transfer_prepared`
  - dense MLA/DSA direct transfer variants
- 支持 `selected_token_counts`，也就是每个 decode row 有不同数量的 sparse token。
- 增加 destination plan cache、NUMA/interleave 分配等传输优化。

这层把 LMCache prepared sparse source 搬进 vLLM-Ascend 的目标 scratch slot。

## 3. FalconKV 端到端数据流

FalconKV 的完整路径可以串成下面几步：

1. Prefill 运行模型，生成每层 MLA latent KV，同时生成/保留 DSA indexer KV。
2. latent KV 作为 group 0 被写入 LMCache/Mooncake，不长期占用 decode worker 的完整 HBM。
3. indexer KV 作为 group 1 走独立路径，常驻或 P->D 传给 decode worker。
4. Decode 计算当前 query 和 indexer 表征，得到每层/每 row 的 top-k 历史 token 选择。
5. vLLM-Ascend sparse offload manager 把这些选择组织成 `GatherPlan`：包含 prefill/decode positions、目标 slot、sparse indices、scratch block table、seq lens 等。
6. LMCache/LMCache-Ascend 根据 prepared sparse source 从外部 KV 读取选中 latent rows，搬入 NPU scratch buffer。
7. Ascend sparse attention kernel 只看滑窗 token + sparse top-k latent token，而不是完整上下文。
8. 新 decode token 的 latent KV 被追加写回外部 KV，frontier 推进，供后续 decode 使用。

这是一条跨调度器、connector、外部 KV cache、NPU transfer kernel、attention kernel 的链路。

## 4. PyPTO Serving 当前方案

### 4.1 Qwen3 路径：普通 dense paged KV resident

Qwen3 runner 位于 `pypto_serving/model/qwen/npu_runner.py` 和 `npu_executor.py`：

- `ModelRunner.init_kv_cache` 默认分配 dense key/value paged KV。
- Qwen NPU runner 在权重/静态 tensor 预热后，用类似 vLLM 的公式计算 HBM KV budget。
- decode kernel 读取/写入同一个 NPU resident paged KV pool。
- 有 block table、slot mapping、device sampling，但没有 sparse/offload/LMCache 语义。

因此 Qwen3 与 FalconKV 的关系较弱：它目前是 dense resident KV serving。

### 4.2 DeepSeek V4 路径：多组本地 resident cache + 模型内 sparse/压缩

DeepSeek V4 runner 位于 `pypto_serving/model/deepseek/npu_runner.py`，核心 cache group 由 `build_deepseek_v4_cache_group_specs` 构造：

| group | 含义 | block size | dtype/宽度 | compress ratio | 作用 |
| --- | --- | ---: | --- | ---: | --- |
| `ori` | 原始/SWA cache | 128 | BF16, 512 | 1 | sliding window / 原始 attention cache |
| `cmp` | 压缩 KV cache | 128 | BF16, 512 | 4 | HCA/CSA 共享的压缩 KV 家族 |
| `idx` | CSA index cache | 128 | INT8, 128 + FP32 scale | 4 | CSA 稀疏索引/检索相关 cache |
| `hca_state` | HCA compressor state | 8 | FP32, 1024 | 1 | HCA 递推压缩状态 |
| `csa_state` | CSA compressor state | 4 | FP32, 2048 | 1 | CSA 递推压缩状态 |
| `csa_inner_state` | CSA inner compressor state | 4 | FP32, 512 | 1 | CSA inner state |

`DeepSeekV4DeviceCache` 在 NPU worker 上直接持有七个 resident tensor：

- `kv_cache`
- `cmp_kv`
- `idx_kv_cache`
- `idx_kv_scale`
- `hca_compress_state`
- `csa_compress_state`
- `csa_inner_compress_state`

`_materialize_decode_device_cache` 按 rank 分片一次性分配这些 tensor。物理容量是 scheduler-visible blocks + `decode_batch` scratch blocks。`_compute_kv_cache_capacity_slots` 根据每张 NPU 剩余 HBM 和 `npu_memory_utilization` 计算能容纳多少个最大序列 slot，失败则 `_alloc_kv_cache_with_retry` 逐步减半。

### 4.3 PyPTO scheduler 的组缓存语义

`pypto_serving/serving/memory/kv_cache.py` 有通用的 `KVCacheGroupSpec` 和 group pool：

- group 名称固定，按 request + partition 维护 block 分配。
- `ensure_group_blocks(total_tokens)` 按每个 group 的 `token_capacity = block_size * compress_ratio` 计算需要的 block 数。
- 多组分配是原子语义：某个 request 需要的所有 group 都满足才提交。
- grouped cache 与 prefix cache 互斥；scheduler 初始化时如果二者同时打开会报错。
- `release_all_group_requests(request_id)` 统一释放该 request 的所有组缓存。

`scheduler.py` 对 grouped cache 还有阶段隔离：

- 如果当前已有 grouped prefill running，则本轮只继续排 prefill。
- 如果当前已有 grouped decode running，则本轮只继续排 decode。
- 这主要是为了避免 DeepSeek 固定 scratch/共享 buffer 在 prefill/decode 混跑时被覆盖。

这与 FalconKV 的 two-groups 表面类似，但目标不同：PyPTO 的 group 是同一个 worker 内的多池本地资源管理；FalconKV 的 group 还承载跨 prefill/decode worker、跨 LMCache 的传输生命周期。

### 4.4 PyPTO DeepSeek kernel 契约

PyPTO 的 `pypto-lib/models/deepseek/v4-flash` 中可见 sparse/compressor kernel：

- `prefill_layer.py` 注释说明 packed prefill 会按 tile 构造 SWA/HCA/CSA 元数据，调用 `prefill_attention_{swa,hca,csa}` 和 MoE。
- `prefill_sparse_attn.py`、`decode_sparse_attn_*` 这类 kernel 从 `cmp_kv` 和 sparse indices gather 压缩 cache rows，再做 sparse attention。
- `npu_executor.py` 加载的 kernel 名包括 `prefill_sparse_attn`、`decode_sparse_attn`、`decode_sparse_attn_csa/hca/swa`。

关键点：这些 sparse kernel 的输入是本地 cache tensor + block table/slot mapping/sparse indices。它们不负责从 LMCache/Mooncake 拉取 latent，也不理解 FalconKV 的 prepared sparse source。

## 5. 逐项对比

| 维度 | FalconKV | PyPTO Serving 当前方案 |
| --- | --- | --- |
| 主要目标 | 长上下文 decode 显存降占用：历史 latent KV 外置，decode sparse 取回 | DeepSeek/Qwen 在 Ascend 上的本地 serving：固定 kernel layout，resident KV/cache |
| 稀疏类型 | 计算稀疏 + 内存稀疏 | 计算稀疏/压缩 cache；不是外部内存稀疏 |
| KV 归属 | latent KV 可在 LMCache/Mooncake，decode worker 只暂存选中 rows | 所有主模型 cache group 常驻当前 worker NPU HBM |
| cache group | group 0 latent，group 1 DSA indexer；生命周期不同 | `ori/cmp/idx/hca_state/csa_state/csa_inner_state`；同 worker 内分组分配 |
| indexer | DSA indexer 是独立 group，decode 用它选 top-k 历史 token | `idx_kv_cache/idx_kv_scale` 是 CSA attention 的本地 index cache |
| prefill/decode 分离 | 明确支持 P/D KV connector、Mooncake 传输、decode window save | 当前文档/代码是单 serving engine 内 worker resident cache；无 LMCache handoff |
| external cache | LMCache 是核心组件 | 没有 LMCache 集成 |
| sparse retrieve | LMCache prepared sparse source + Ascend transfer kernel | 无外部 retrieve；kernel 从本地 `cmp_kv`/`idx_kv` 读 |
| scratch buffer | decode 取回 selected latent rows 到 scratch/load buffer | 每组物理 pool 额外加 `decode_batch` blocks 作为固定 scratch/隔离 padding |
| 调度器关注点 | window save 完成状态、connector lifecycle、group 间不同传输策略 | continuous batching、grouped phase lock、MTP speculative 状态 |
| prefix cache | LMCache/connector 参与，语义已超出普通 prefix cache | grouped cache 与 prefix cache 互斥；DeepSeek dev note 要 `--no-enable-prefix-caching` |
| 适配面 | vLLM core + vLLM-Ascend + LMCache + LMCache-Ascend | pypto-serving runner/scheduler + pypto-lib kernels |

## 6. 两边最容易混淆的概念

### 6.1 `idx` / DSA indexer 不是完全同一个东西

FalconKV 里的 DSA indexer group 是系统级角色：它被保留下来用于从长历史中选 token，然后驱动外部 latent KV retrieve。

PyPTO DeepSeek 里的 `idx` group 是 CSA kernel 的本地 index cache，shape 是 `21 layers * blocks * 128 * 1 * 128` INT8，另有 FP32 scale。它服务于本地 sparse/compressed attention，并没有伴随外部 KV 读取协议。

### 6.2 `sparse attention` 不等于 `sparse offload`

PyPTO 的 sparse attention kernel 已经能基于 sparse indices 读 `cmp_kv` 的一小部分 rows 做 attention，这属于计算侧/访问侧稀疏。

FalconKV 的 sparse offload 是更外层的系统机制：`sparse indices` 先变成外部 KV 的 gather plan，然后把 selected latent 从 LMCache/Mooncake 拉回 NPU scratch，最后才进 sparse attention。

### 6.3 两边的 cache group 抽象层次不同

PyPTO 的 `KVCacheGroupSpec` 是同一个进程/worker 里的本地内存池配额。它解决 heterogeneous cache page size、compress ratio、rank partition 和 block 表生成问题。

FalconKV 的 two-groups 是 serving 系统级 cache lifecycle。group 0 和 group 1 可以走不同 connector、不同存储位置、不同 save/load 策略。

## 7. 如果把 FalconKV 思路迁到 PyPTO，需要补什么

### 7.1 Cache/存储层

PyPTO 需要一个外部 KV cache 接口，至少覆盖：

- prefill 保存每 token/layer latent KV。
- decode window 增量保存和 committed frontier。
- 按 request/layer/token positions 查询和准备 sparse source。
- 支持 variable selected token counts。
- 支持本地 HBM scratch destination plan。

这相当于引入 LMCache adapter 或实现一个 PyPTO-native 的简化 LMCache。

### 7.2 Scheduler 层

当前 PyPTO scheduler 只知道“为 request 分配 group blocks 并推进 token 状态”。要支持 FalconKV，需要新增：

- prefill/decode KV lifecycle event。
- decode 前的 sparse retrieve pending/ready 状态。
- retrieve 失败、超时、重试、取消时的 request 状态处理。
- decode window save 的完成状态和 backpressure。
- 如果 P/D 分离，还需要跨 worker/session 的 cache ownership。

现有 grouped phase lock 可以保护固定 scratch，但不能表达外部 IO pipeline。

### 7.3 Runner/kernel 参数层

DeepSeek runner 目前向 kernel 传的是 resident tensor handles：

- `kv_cache`
- `cmp_kv`
- `idx_kv_cache`
- `idx_kv_scale`
- 各类 state cache
- block table / slot mapping / sparse indices

FalconKV 风格则需要把“外部取回后的 selected latent rows”作为新的 device buffer/source 传入 attention，或者复用某个本地 `cmp_kv`/scratch pool 作为 staging area。需要明确：

- selected rows 的 layout 是否等价于现有 `cmp_kv` rows。
- 每层 top-k 数量是否固定；如果不固定，kernel 是否接受 `selected_token_counts`。
- scratch rows 如何跨 rank、layer、decode row 编址。
- decode kernel 是否能区分 resident compressed cache 与 retrieved latent cache。

### 7.4 与 PyPTO DeepSeek 当前 cache 的关系

可能有两种迁移路线：

1. 保守路线：保留 PyPTO 当前 `ori/cmp/idx/state` resident cache，只把超过窗口或超过 resident 容量的 latent/压缩 KV 外置。这样对 kernel 改动较小，但内存收益有限，系统复杂度上升。
2. 激进路线：让 `cmp` 或 latent 大池外置，`idx/state` 保持 resident，decode 前按 sparse index retrieve 到 scratch。这样更接近 FalconKV，但要改 runner、scheduler、cache manager 和 kernel 参数。

从 FalconKV 的设计看，它更接近第二种：indexer/state 小而常驻，大 latent 外置。

## 8. 对 PyPTO 当前方案的评价

### 优势

- 本地化强：没有外部 cache/网络/IPC 路径，延迟来源更可控。
- 调度器和 runner 边界清楚：scheduler 发 block IDs，runner 降低成 kernel 需要的 block table/slot mapping。
- DeepSeek V4 的 cache heterogeneity 建模已经比较完整：`ori/cmp/idx/state` 分组、compress ratio、rank partition、MTP 都在 serving 层可见。
- 对 pypto-lib 固定 shape kernel 友好，很多复杂性被提前固化到 metadata builder 和 resident buffers。

### 局限

- 长上下文容量受每张 NPU HBM 直接限制；`npu_memory_utilization` 只是在本地 HBM 内做预算。
- `grouped cache` 禁用 prefix cache，因此暂时没有通用前缀复用和 DeepSeek group cache 共存的路径。
- 没有外部 KV cache、没有 P/D disaggregation、没有 sparse retrieve。
- 如果上下文非常长，即使 compute sparse，resident `cmp/idx/state/ori` 池仍要为最大 active slot 预留容量。
- sparse indices 的生成和使用更偏 kernel 内/host metadata，本身不形成可插拔的外部 KV gather plan。

## 9. 与 FalconKV 对比后的关键判断

如果目标是“让 DeepSeek/Qwen 在 Ascend 上跑通并保持低系统复杂度”，PyPTO 当前方案更直接。

如果目标是“支撑更长上下文或更高并发，把历史 KV 从 HBM 挪出去，只为 decode 拉回 top-k token”，FalconKV 覆盖的是 PyPTO 当前没有的系统层能力。

所以后续对比性能或迁移价值时，不应只问“谁的 sparse attention kernel 更快”，而要拆成三层：

1. Kernel 层：PyPTO sparse/compressor kernel vs vLLM-Ascend sparse attention/transfer kernel。
2. Runtime 层：PyPTO resident group cache vs FalconKV scratch + prepared sparse source。
3. Serving 系统层：PyPTO 单 worker continuous batching vs FalconKV P/D connector + LMCache external KV lifecycle。

## 10. 后续建议检查点

下一步如果要做更实的迁移/benchmark 对比，建议按下面顺序验证：

1. 明确 PyPTO DeepSeek 的 `cmp_kv` 是否语义上等同 FalconKV 的 MLA latent，还是只是 DeepSeek compressor 后的压缩 KV。
2. 在 pypto-lib kernel 中定位 decode sparse attention 的完整签名，确认它是否能接受外部 scratch source 替换本地 `cmp_kv`。
3. 量化 PyPTO 当前每个 active slot 的 HBM 成本：把 `build_deepseek_v4_cache_group_specs` 的 `page_size_bytes` 乘以各 group `max_blocks_per_seq`。
4. 对比 FalconKV retrieve 的 top-k token 数与 PyPTO CSA/HCA kernel 的 top-k/window 固定值。
5. 决定 PyPTO 是否需要接 LMCache，还是实现一个更窄的 external KV store。
6. 如果要上 P/D 分离，需要先在 PyPTO scheduler/engine 增加 request KV ownership 和跨 worker transfer event。

## 11. 本次未做

- 未运行 PyPTO 的 Qwen3/DeepSeek NPU 测试；本任务是代码结构与方案对比。
- 未修改 `../pypto-serving` 代码。
- 未 reset 或清理 `pypto-lib` 子模块 modified 状态。

