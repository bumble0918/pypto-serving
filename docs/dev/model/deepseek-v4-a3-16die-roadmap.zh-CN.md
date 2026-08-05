# DeepSeek V4 Flash 昇腾 A3 单机 16 Die 推理服务路线图

## 1. 目标

在昇腾 A3 单机 8 卡、16 die 上提供 DeepSeek-v4-Flash 端到端推理服务。

一期目标日期为 2026 年 9 月 30 日，不涉及 Prefill/Decode（P/D）分离，目标配置为：

- Attention：DP4 × TP4；
- MoE：EP16；
- LM-head：TP4；
- 支持 MTP；
- 短 Prefill 使用 DP；
- 超长 Prefill 引入 CP；
- 支持 DeepSeek V4 异构 KV Cache 和 Compressor State 的 Prefix Cache。

二期支持不同并行配置的 P/D 分离、缓存传输以及 DSpark 投机推理。

## 2. 估算口径

文档中的工作量以“传统工程人日”为基础；“工程师 + Agent 配对人日”表示一名工程师使用一个
Codex 类编码 Agent 工作一天，并不表示 Agent 无人值守运行一天。

工作量包含实现、代码评审修改、单元测试和基础 NPU 验证，不包含：

- 等待共享 A3 机器和模型权重的时间；
- 16-rank 联调中发现重大编译器或 Runtime 缺陷后的整体重构；
- 新建准确率数据集评测流水线；
- 仓库以外的生产 SRE 部署工作；
- 一期完整的 1M Context 认证。

建议配置 7～8 个“工程师 + Agent”配对，至少并行组织三条主线：

1. PyPTO 与 pypto-lib 分布式内核；
2. Serving 拓扑、Scheduler 和 Prefix Cache；
3. 权重、真机联调、性能与稳定性。

## 3. 分仓时间线总览

| 时间线 | `pypto` | `pypto-lib` | `pypto-serving` | `pypto-dev` / 顶层文档 |
|---|---|---|---|---|
| **8.4～8.14：设计与基线** | 验证 16-rank 基础通信；验证 TP4、EP16 多通信域；识别编译器/Runtime 缺口 | 设计 Attention TP4 权重和张量切分；梳理 EP16 buffer、signal、专家布局；建立 8-rank Kernel 基线 | 设计 Parallel Mesh 和 rank mapping；Cache partition 改为 Attention DP 语义；设计异构 Cache Bundle；恢复稳定测试基线；冻结一期 Context 范围 | 研究 CANN CP/Zig-zag 实现；记录拓扑、缓存和 Context 设计决策 |
| **8.15～8.28：16-rank 与 EP16** | 完成 16-rank collective 修复；支持 TP4 和 EP16 通信域并存；完成通信冒烟测试 | 实现 MoE EP16；调整 dispatch/combine、recv buffer 和 signal；Prefill/Decode/MTP 支持 world16 编译 | 移除 CLI/Executor/Runner 固定 8-rank 限制；接入 16-die 启动和测试；实现 EP16 专家权重加载；降低 Host DDR 和启动内存峰值 | 持续提供 EP/CP 参考；记录 16-rank 通信和权重布局决策 |
| **8.29～9.7：目标并行拓扑** | 修复 TP4 联调发现的通信域、signal 和 codegen 问题；验证 TP4 → EP16 → TP4 连续通信 | 实现 Attention TP4 Prefill/Decode；实现 O-projection 归约；LM-head TP4 接入显式通信域 | Scheduler 按 4 个 Attention DP partition 调度；请求映射到 TP4 group；实现 TP4 权重切分/上传以及 Cache/请求元数据分发 | 发布目标拓扑和权重布局 ADR |
| **9.8～9.14：MTP 与 Prefix Cache** | 修复 MTP、Prefix Cache 联调暴露的 Runtime 问题 | 恢复 TP4/EP16 下的 Prefill/Decode MTP；支持 Prefix 命中后的尾部重算或状态恢复 | 实现异构 `PrefixCacheBundle`；原子管理 KV、压缩 KV、Index/Scale 和 Compressor State；实现 refcount、LRU、COW 和独立 Decode scratch pool；验证 hit/miss 一致性 | 记录 Cache Bundle、边界恢复和二期传输接口决策 |
| **9.15～9.21：CP4 与 Prefix 稳定性** | 支持 CP 所需 all-gather；修复通信计算重叠问题 | 实现 CP4 Zig-zag、SWA 前 128 token 通信、CSA 前 4 token overlap、Compressed Cache gather/reorder，以及统一 Decode Cache 布局转换 | Scheduler 按阈值选择 DP/CP Prefill；测试 Prefix 并发共享、COW、取消、抢占、淘汰和内存压力 | 对照 CANN Recipe 验证算法；更新 CP 和 Cache 布局文档 |
| **9.22～9.26：性能与稳定性** | 优化 16-rank collective；排查死锁和 Runtime 稳定性 | 优化 EP16 all-to-all-v、TP4/CP 通信；分析 MTP acceptance 和净收益 | 运行 ISL/OSL、并发、Prefix 命中率矩阵；调整 DP/CP 阈值、batch 和 Cache 容量；完成至少 8 小时稳定性测试；输出 8-die/16-die 对比 | 汇总性能分析和已知限制 |
| **9.27～9.30：发布** | 固定并发布已验证的 PyPTO 编译器/Runtime revision | 固定 DeepSeek Kernel revision、目标拓扑和 CP 配置 | 更新 pypto-lib submodule；发布 8 卡 16 die 部署配置、验收测试、性能报告、回退方案及 Context/并发/CP 限制 | 发布最终架构文档和二期 P/D、DSpark 接口规划 |
| **9.30 目标** | 16-rank、多通信域稳定运行 | DP4×TP4、EP16、LM-head TP4、MTP 和约定的 CP4 Kernel | 16-die 端到端服务、异构 Prefix Cache、短 DP/长 CP 路由 | 架构决策、已知限制和二期设计完整 |

## 4. 仓库职责

| 仓库 | 项目职责 |
|---|---|
| `pypto-serving` | CLI/配置、Parallel Mesh、Scheduler、Cache 所有权、Prefix Cache、权重加载、NPU Executor/Runner、API 和端到端测试 |
| `pypto-serving/pypto-lib` | DeepSeek V4 Prefill、Decode、MoE、LM-head、MTP 和 CP Kernel |
| `pypto` | 多通信域、16-rank collective、Resident Distributed Tensor 的 DSL/编译器/Runtime 支撑 |
| `pypto-dev` | CANN Recipe 的 CP metadata、Zig-zag 切分和缓存通信参考，不作为生产依赖 |
| `pypto_top_level_documents` | 跨仓架构决策和设计文档 |

`pypto-lib` 是 `pypto-serving` 的 submodule。相关修改应先在 pypto-lib 仓合入，再在
pypto-serving 中更新 submodule revision。

## 5. 目标拓扑与缓存所有权

```text
EP16：{0, 1, ..., 15}

Attention DP partition 0 / TP group 0：{0, 1, 2, 3}
Attention DP partition 1 / TP group 1：{4, 5, 6, 7}
Attention DP partition 2 / TP group 2：{8, 9, 10, 11}
Attention DP partition 3 / TP group 3：{12, 13, 14, 15}

LM-head TP4：默认复用以上四个 Attention TP4 group
```

Cache partition 属于 Attention DP partition，而不是 EP rank。因此目标拓扑只有 4 个逻辑
Cache partition。需要解除当前 world size、Attention DP、EP、Cache partition 和 Kernel
rank 数隐式相等的约束。

## 6. 一期任务与工作量

### Epic 0：规格、基线和入口门槛

| ID | 任务 | 涉及仓库/模块 | 工作量 | 验收条件 |
|---|---|---|---:|---|
| P0.1 | 冻结 16-die rank map、Parallel Mesh、Cache 所有权、Context 和 SLO | `pypto-serving`；顶层设计文档 | 2～3 人日 | DP/TP/EP/CP 和 Cache partition 语义无歧义 |
| P0.2 | 建立现有 8-rank DP8/EP8 准确率和性能基线 | `pypto-serving` 测试、Benchmark、Profiling | 3～5 人日 | 可复现 TTFT、TPOT、吞吐、HBM、Host DDR 报告 |
| P0.3 | 恢复稳定测试基线，隔离长时间不退出用例 | `pypto-serving` DeepSeek/Parallel/Cache/Scheduler 测试 | 2～4 人日 | 选定测试集稳定结束并全绿 |
| P0.4 | 冻结一期 Context 分级目标 | `pypto-serving`、`pypto-lib` 配置和测试矩阵 | 1～2 人日 | 不因模型元数据隐含承诺 128K/1M |

合计：**8～14 人日**。

### Epic 1：Parallel Mesh 与 16-rank 基础设施

| ID | 任务 | 涉及仓库/模块 | 工作量 | 验收条件 |
|---|---|---|---:|---|
| P1.1 | 新增 `DeepSeekV4ParallelMesh` 和 world16/DP4/TP4/EP16/LM TP4 配置校验 | `pypto-serving` Parallel Config、CLI、Engine Config | 4～6 | 生成 4 个 TP4 group 和 1 个 EP16 group |
| P1.2 | 验证并扩展多通信域并存能力 | `pypto` Distributed IR、通信域、Codegen、Runtime | 6～12 | TP4 collective → EP16 all-to-all-v → TP4 collective 可反复执行 |
| P1.3 | 拆分 world、Attention DP/TP、EP、LM-head TP、CP Kernel Contract | `pypto-serving` Executor/Runner；`pypto-lib` Config | 3～5 | 不再假设 `EP_WORLD_SIZE == layout.ranks` |
| P1.4 | 增加 16-rank 冒烟程序和诊断信息 | `pypto`、`pypto-lib`、`pypto-serving` | 4～7 | 16-rank 编译、启动、通信、退出可反复通过 |

合计：**17～30 人日**。

### Epic 2：MoE EP16

| ID | 任务 | 涉及仓库/模块 | 工作量 | 验收条件 |
|---|---|---|---:|---|
| P2.1 | 参数化 EP16 和每 rank 16 experts | `pypto-lib` Config、MoE、Routed Expert Kernel | 7～11 | EP16 单层结果满足量化误差要求 |
| P2.2 | 调整 dispatch/combine、route、signal 和 recv 上界 | `pypto-lib`；必要时 `pypto` | 5～8 | 极端路由不溢出、不死锁 |
| P2.3 | EP16 权重加载及分层/按 rank 流式上传 | `pypto-serving` Weight Loader、Runner | 5～9 | 专家映射正确，启动时间和 Host DDR 峰值达标 |
| P2.4 | EP16 Kernel 与完整模型测试 | `pypto-lib`、`pypto-serving` | 4～7 | world16 + Attention TP1 + EP16 确定性生成通过 |

合计：**21～35 人日**。

### Epic 3：Attention DP4×TP4、LM-head TP4 与 MTP

| ID | 任务 | 涉及仓库/模块 | 工作量 | 验收条件 |
|---|---|---|---:|---|
| P3.1 | 明确 Attention/Dense 权重 TP4 切分、collective 点和 Cache 布局 | `pypto-lib`、`pypto-serving` | 4～7 | 每个 Tensor 和量化 Scale 布局评审通过 |
| P3.2 | 实现 TP4 Prefill Kernel | `pypto-lib` Projection、Attention、O-proj、Forward | 10～16 | TP4 Prefill 与 TP1 reference 一致 |
| P3.3 | 实现 TP4 Decode Kernel | `pypto-lib` Decode Attention/Forward | 10～16 | TP4 Decode 与 TP1 reference 一致且无 signal 串扰 |
| P3.4 | TP4 Attention/Dense 权重切分和上传 | `pypto-serving` Weight Loader、Resident Upload | 6～10 | 4 个唯一 TP shard 被 4 个 DP group 正确复用 |
| P3.5 | 请求从单 rank 路由改为 Attention DP partition/TP4 group | `pypto-serving` Scheduler、IPC、Worker、Runner | 8～13 | 一个请求由正确的 4 个 rank 执行且只输出一份结果 |
| P3.6 | LM-head TP4 使用显式 Mesh | `pypto-lib` LM-head/MTP；`pypto-serving` Executor | 3～5 | 4 个 LM-head TP4 group 互不串扰 |
| P3.7 | 恢复 DP4/TP4/EP16 下的 MTP1 | `pypto-lib` MTP；`pypto-serving` Runner/Scheduler | 6～10 | MTP 开关准确率、页边界和 acceptance 指标正确 |
| P3.8 | 目标拓扑端到端准确率与性能测试 | `pypto-serving`、`pypto-lib` | 6～10 | 确定性、Sampling、并发和 Streaming 通过 |

合计：**53～87 人日**。

### Epic 4：DeepSeek 异构 Prefix Cache

| ID | 任务 | 涉及仓库/模块 | 工作量 | 验收条件 |
|---|---|---|---:|---|
| P4.1 | 定义覆盖全部 KV/Index/Compressor State 的 Cache Bundle | `pypto-serving` Cache Model、设计文档 | 3～5 | Bundle 标识全部物理组、边界、partition 和布局版本 |
| P4.2 | 实现 Bundle 原子分配、查询、发布、refcount、LRU | `pypto-serving` KV Cache Manager | 8～13 | 不可能出现部分 Cache Group 命中 |
| P4.3 | 接入 Scheduler 和请求生命周期 | `pypto-serving` Scheduler、IPC、Async Engine | 5～8 | hit/miss、取消、抢占、完成均无引用泄漏 |
| P4.4 | 实现不可变共享、COW Tail 和独立 Decode Scratch Pool | `pypto-serving` DeepSeek Runner；必要时 `pypto-lib` | 8～13 | 共享页不会被清零或覆盖，Prefill/Decode 可安全共存 |
| P4.5 | Prefix 命中后恢复 Compressor/MTP 边界状态 | `pypto-serving`、`pypto-lib` | 5～9 | 127/128/129 等边界 hit/miss 输出一致 |
| P4.6 | 增加指标和压力测试 | `pypto-serving` | 6～10 | 并发同前缀、淘汰、取消、MTP 和内存压力测试通过 |

合计：**35～58 人日**。初版只发布完整的 128-token 边界。

### Epic 5：超长 Prefill CP

| ID | 任务 | 涉及仓库/模块 | 工作量 | 验收条件 |
|---|---|---|---:|---|
| P5.1 | 选择一期 CP 拓扑和 DP/CP 切换语义 | `pypto-lib`、`pypto-serving`；参考 `pypto-dev` | 3～5 | 选择一个初始 CP degree，建议 CP4 |
| P5.2 | CP metadata 和 Zig-zag 序列切分 | `pypto-lib` Prefill Metadata；`pypto-serving` Input Builder | 6～10 | 非整齐长度下 token/position/causal order 正确 |
| P5.3 | SWA、Compressor overlap、Compressed Cache gather/reorder | `pypto-lib`；必要时 `pypto` | 15～25 | CP Prefill 数值与非 CP 一致 |
| P5.4 | CP 输出转换为统一 DP4/TP4 Decode Cache Bundle | `pypto-lib`、`pypto-serving` | 8～13 | CP Prefill 后可直接 Decode，无需重算 Prompt |
| P5.5 | Scheduler 短 DP/长 CP 路由 | `pypto-serving` Scheduler、Worker、Config | 4～7 | 阈值可配置且满足并发限制 |
| P5.6 | Benchmark CP degree、阈值和长 Context 准确率 | `pypto-serving`、`pypto-lib` | 8～13 | 约定 Context 下 CP 有明确 TTFT 收益 |

合计：**44～73 人日**。一期建议只承诺一种 CP degree 和明确 Context 档位。

### Epic 6：服务收敛与发布

| ID | 任务 | 涉及仓库/模块 | 工作量 | 验收条件 |
|---|---|---|---:|---|
| P6.1 | API、Streaming、取消、超时和启动验证 | `pypto-serving` Server、Engine、IPC、CLI | 3～5 | 并发下 Completion/Chat/Streaming/取消正确 |
| P6.2 | 标准性能矩阵与回归门槛 | `pypto-serving` Benchmark、报告 | 5～8 | 完整报告 TTFT、TPOT、吞吐等指标 |
| P6.3 | 长短混合、MTP、Prefix、内存压力稳定性 | `pypto-serving`、`pypto-lib`、必要时 `pypto` | 5～9 | 至少 8 小时无死锁、缓存串扰、内存持续增长 |
| P6.4 | 部署、回退、Profiling 和限制文档 | `pypto-serving`；顶层文档 | 2～4 | 新环境可复现启动和验收 Benchmark |

合计：**15～26 人日**。

## 7. 一期工作量与关键路径

| 范围 | 传统估算 | 工程师 + Agent 估算 |
|---|---:|---:|
| 规格与基线 | 8～14 人日 | 5～9 配对人日 |
| Mesh 与 16-rank | 17～30 | 12～23 |
| EP16 | 21～35 | 16～28 |
| Attention DP4/TP4 与 MTP | 53～87 | 40～69 |
| 异构 Prefix Cache | 35～58 | 22～39 |
| CP Prefill | 44～73 | 34～60 |
| 服务收敛与发布 | 15～26 | 11～22 |
| **一期合计** | **193～323 人日** | **140～250 配对人日** |

关键路径：

```text
拓扑冻结
  → Parallel Mesh / 多通信域
  → Attention TP4 Prefill + Decode
  → TP4 Group 请求路由
  → MTP 恢复
  → 端到端验收
                ├→ 异构 Prefix Cache
                └→ CP Prefill 与 Cache 布局转换
```

若进度落后，范围收缩顺序为：

1. 保留 world16、Attention DP4×TP4、EP16、LM-head TP4；
2. 保留 MTP1；
3. 保留 128 对齐的异构 Prefix Cache；
4. 保留短 Prefill DP；
5. CP 只保留一种 degree 和较小的 Context 范围；
6. CP8/CP16、128K、1M 延后。

## 8. Agent 配置下的团队规模判断

按 8 周、70% 有效项目时间估算：

| 工程师-Agent 配对数 | 8 周有效容量 | 9.30 判断 |
|---:|---:|---|
| 4 | 约 112 配对人日 | 完整一期不可行，需要后移 CP 或高级 Prefix 功能 |
| 5 | 约 140 | 只有乐观估算可容纳，风险很高 |
| 6 | 约 168 | 核心拓扑、MTP、Prefix 可行，CP 必须严格限范围 |
| 7 | 约 196 | 较合理，需要三条主线并行 |
| 8 | 约 224 | 完整一期推荐配置，但仍需要 Gate 和范围控制 |

Agent 对文档、测试和 Serving 代码帮助较大，对 NPU Kernel、collective 死锁、数值误差、性能
实验和长稳测试帮助有限，不能简单按 2 倍效率折算。

## 9. 二期：P/D 分离

| ID | 任务 | 涉及仓库 | 工作量 |
|---|---|---|---:|
| P7.1 | 独立 Prefill/Decode Worker Role 和 Mesh | `pypto-serving` | 6～10 人日 |
| P7.2 | 可序列化 Cache Bundle 和投机状态 Descriptor | `pypto-serving`、顶层文档 | 6～10 |
| P7.3 | Local DDR、分布式 DDR/设备传输 Backend | `pypto-serving`；必要时 `pypto` | 15～25 |
| P7.4 | 不同 P/D 拓扑间 Cache 布局转换 | `pypto-lib`、`pypto-serving` | 12～20 |
| P7.5 | P/D Router、准入、流控和请求状态机 | `pypto-serving` | 10～15 |
| P7.6 | 取消、超时、重试和半传输清理 | `pypto-serving` | 8～12 |
| P7.7 | P/D 准确率、性能、饱和与恢复测试 | `pypto-serving`、`pypto-lib`、必要时 `pypto` | 9～13 |

P/D 分离合计：**66～105 人日，约 44～76 配对人日**。

## 10. 二期：DSpark

| ID | 任务 | 涉及仓库 | 工作量 |
|---|---|---|---:|
| P8.1 | 将 MTP Boolean 改为通用投机推理接口 | `pypto-serving` | 6～10 人日 |
| P8.2 | DSpark Draft/Verify Kernel 和权重 Contract | `pypto-lib`、`pypto-serving` | 20～35 |
| P8.3 | 可变 proposal 的 reserve、accept、commit、rollback | `pypto-serving` | 10～15 |
| P8.4 | Sampling 正确性和可传输投机状态 | `pypto-serving`、`pypto-lib` | 6～10 |
| P8.5 | Acceptance、加速比、内存和稳定性 Benchmark | `pypto-serving` | 10～15 |

DSpark 合计：**52～85 人日，约 39～68 配对人日**。

## 11. 一期验收矩阵

| 维度 | 必测场景 |
|---|---|
| 拓扑 | 8-rank 兼容；world16 目标拓扑 |
| 生成 | Greedy、Temperature Sampling、Streaming、Stop |
| MTP | 开/关、接受/拒绝 Draft、跨页边界 |
| Prefix | miss、hit、同前缀并发、不同 suffix、淘汰、取消、抢占 |
| 边界 | 127/128/129、511/512/513 Prompt Token |
| Context | 短 DP 和一期约定的长 Context CP |
| 并发 | 1、4、16、32 及支持的最大值 |
| 稳定性 | 长短混合、内存压力、重复启停、至少 8 小时长稳 |
| 指标 | TTFT/TPOT P50/P90/P99、输入/输出吞吐、MTP acceptance、Prefix 命中 token、HBM 和 Host DDR 峰值 |

不能仅凭短 Prompt、单请求、确定性生成测试宣布 16-die 一期完成。
