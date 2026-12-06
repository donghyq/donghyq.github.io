---
title: "MiniMax Forge V2.0 架构解析：万卡 Agent RL 基础设施"
date: 2026-12-06 20:00:00 +0800
categories: [LLM Infra, RL]
tags: [rl-infra, agentic-rl, minimax, forge, verl, sglang, mooncake, fp4]
description: "拆解 MiniMax M4 背后的万卡 Agent RL 基础设施 Forge V2.0：前瞻式预测调度、Semi-Async + Fast MegaEngine、双向逐位对齐、Rollout 路由反哺、HBM holder 零闲置容错与 FP4 RL 优化器数值细节。"
math: true
toc: true
---

## 太长不看（TL;DR）

2026 年 12 月 4 日，MiniMax 发布了 2.74T 参数（66B 激活）、1M 上下文的开源基座模型 MiniMax M4，并公开了支撑其大规模后训练的 RL 基础设施 **Forge V2.0** [1, 2]。在万卡级集群上，研发团队每天并行运行几十组领域专家 RL 与多教师在线蒸馏（MOPD）实验，RL 算力投入达到预训练的 20% [3]。

把 Forge V2.0 拆开看，它不是一堆孤立优化的拼盘，而是围绕**训练稳定性、RL 数值正确性、单卡有效吞吐**三个目标重构出的系统工程范式。最值得精读的五个核心判断如下：

1. **RL 调度不能套用在线 Serving 的被动响应思维——它是全局可控的封闭系统**。在线推理无法预知下一个外部请求何时到达，只能等队列堆高再扩缩容；但 RL 调度器清楚每条轨迹在第几轮、正在调哪个沙箱工具、攒了多长上下文。Forge 通过 AFlow 全局会话表每 5s 预测未来负载，提前 **5–10s 原地热切换 Prefill/Decode 角色**，相比固定 P/D 配比把有效吞吐提升了 **51%**，相比滞后式被动切换高出 **13%**。
2. **纯混部与纯分离都卡在多轮长尾上，Semi-Async + 低延迟快车道是更优折中**。纯混部进入训练前必须暂停或排空未完成的长尾轨迹；纯分离把算力比例写死，负载波动时算力利用率低且全局 off-policy 漂移难控。Forge 大盘保持训推共卡，仅在训练窗口留出极少量算力跑多 Batch 持久化融合核 **Fast MegaEngine**（单流 >835 tok/s，32 并发 5,150 tok/s），优先拉取阻塞 FIFO 队头或组内最后一条慢轨迹，长尾推理耗时缩短约 **60%**。
3. **训推逐位对齐（Bitwise Alignment）不必以牺牲 20% 推理吞吐为代价**。社区普遍习惯在算法侧用 Router Replay 或 Truncated IS 容忍训推偏差；Forge 选择在系统侧直接抹平数值漂移，核心原则是**保 Rollout 优先**——MoE 等推理重头模块让 Trainer 反过来调推理的 `MegaMoE` 核，RMSNorm 等轻量模块让推理对齐训练核。最终端到端保留 **95.64%** 效率（Rollout 97.25%），把 Bitwise 对齐做成了生产常态。
4. **Rollout 刚跑出的精确元数据，应直接反哺本步 Trainer**。预训练做 MoE 负载均衡只能用历史步猜未来；RL 训练步吃的正是刚采样完的这批轨迹。Forge 直接用 Rollout 逐 Token 专家路由驱动训练侧跨机 Shuffle 和机内零常驻显存临时复制（**Rollout-Driven EPLB**），训练提速 ~**15%**、Decode 提速 **18%**；用 **Tree-MSA** 重链优先前缀树把多轮重分词分叉训练加速 **1.77×**；用 **Rollout Anchor Replay（RAR）** 只在真实发生拒绝的高熵位置训练投机解码 Draft 模型，压住了策略漂移。
5. **万卡容错的核心是“状态损失最小 + 恢复代价最低 + 冗余资源零空转”**。推理进程崩溃后，通过本机常驻轻量 `holder` 进程托管 HBM 权重句柄，**约 7 秒原地复活**；每轮异步快照落盘后立刻释放 Host DRAM 反哺给 Rollout 当 L3 KV 池；备机池平时跑低优 Rollout 并贡献 DRAM/SSD，故障时秒级抢占接替，把集群有效运行时间（ETTR）推到 **>96%**。

### Forge V2.0 核心子系统与实测指标一览

| 子系统模块 | 解决的核心痛点 | 关键工程机制 | 公开实测数据 [1, 2] |
|---|---|---|---|
| **Predictive Rollout Scheduling** | 迭代初期 Reprefill 洪峰与中段 P/D 比例剧烈摆动 | AFlow 全局会话表每 5s 预测工具耗时与返回长度；启动期预留虚拟地址捕获双计算图，5–10s 原地热切 P/D | Rollout 有效吞吐比固定 P/D **+51%**，比被动切换 **+13%** |
| **Semi-Async + Fast MegaEngine** | 长程多轮慢轨迹卡死 FIFO 窗口队头与切换屏障 | 大盘共卡切入训练，少量算力（或 OPD 闲置专家节点）跑融合稀疏注意力/MoE/DSpark 的持久化 Megakernel | 单流 **>835 tok/s**，32 并发 **5,150 tok/s**；长尾 **−60%**，端到端 **1.2×–1.3×** |
| **Checkpoint Service & Delta 热切** | 40+ 领域教师专家在 MOPD 中独占实例算力空转 | 多级内存平面统一存储与权重重分片；同源基座专家权重差值 Delta 压缩至 1%–10%，RDMA 拉取卡上解压 | 3T 规模专家切换耗时 **<10s** |
| **双向 Bitwise 算子对齐** | 训推前向数值漂移污染策略梯度、排障成本极高 | `split-k=1` GEMM + 固定树 AllReduce 保批不变性；重算子（MoE）训调推，轻量算子（Norm）推调训 | 推理效率 **97.25%**，训练 **87.50%**，端到端 **95.64%** |
| **Tree-MSA & Rollout-Driven EPLB** | 重分词/改写导致前缀重复算；3T MoE 专家负载倾斜 | 重链优先前缀树展平 + 按可见面积均衡 CP；Rollout 精确路由驱动训练跨机 Shuffle 与机内临时副本 | Tree-MSA 后段训练 **1.77×**；EPLB 训练 **+15%**，Decode **+18%** |
| **分层容错与可抢占备机池** | 万卡级软硬件故障打断长程沙箱轨迹、热备机闲置 | 每 Iter 异步快照（回退 ≤1 Iter）+ Host DRAM 反哺 L3 KV + HBM `holder` 原地恢复 + 备机跑低优采样 | Rollout 原地恢复 **~7s**；集群 **ETTR > 96%**；MFU **35%–44%**；TPM/chip **7.5M–14.5M** |

---

## 1. 全局架构：从单机代码隔离到万卡平台分层

在 Forge V1.0（支撑 MiniMax M2.5）阶段，核心目标是跑通黑盒/白盒 Agent 的端到端强化学习；进入 M4 时代，模型参数放大到 2.74T、上下文拉长到 1M、并发沙箱达到数百万级别，单靠代码层面的模块化已经撑不住。Forge V2.0 将整套系统切分为五个职责清晰的平面：

![Forge V2.0 总体系统架构](/assets/img/posts/minimax-forge-v2-rl-infra/fig-00-forge-overall.svg)

1. **Agent 执行层（AFlow）**：彻底从 RL 引擎中拆出，通过标准 OpenAI / Anthropic 协议的推理网关对接 Claude Code、Codex、OpenCode、MiniMax Code 等黑盒/白盒 Harness，管理海量有状态容器与沙箱。
2. **全局控制平面**：由 `Predictive RL Scheduler`（负责 P/D 角色热切、长尾路由、故障换机）与 `Expert Scheduler`（负责 MOPD 多专家时分复用）组成。
3. **大盘共卡算力池**：保留 `Colocated Rollout & Trainer + Partial Rollout` 主范式，推理侧采用 **EPD（Encode–Prefill–Decode）三分离**，其中 Vision Encoder 独立成池供推理和训练共用，Decode 侧再细分常规高吞吐池与低延迟 `Fast MegaEngine`。
4. **统一状态与存储平面**：由 `Checkpoint Service` 统管共享盘、分布式 Host DRAM 与 HBM 之间的权重重分片与高速流动；分布式存储池同时承载 `Vision Embeddings`、`Global KV Cache (L3)` 和 `Weights & Delta States`。
5. **可抢占备机池（Standby Pool）**：打破“热备机平时干等”的浪费模式，无故障时全部作为低优先级 Rollout 节点参与采样，同时贡献本机 DRAM 和 SSD 扩容全局存储池。

---

## 2. 以预测为中心的调度：Predictive Scheduling 与 Semi-Async

多轮 Agent RL 的推理负载在单次迭代内会剧烈摆动。迭代开始时，权重刚刚更新，上一轮的 KV Cache 全部作废，所有在途轨迹同时涌入，形成一波巨大的 **Reprefill 洪峰**；迭代中段，随着多轮工具返回推进，Prefill 与 Decode 的最优算力配比持续漂移；到了迭代末尾，少数需要调 5–10 轮工具的慢轨迹拉出长尾，集群并发迅速跌空。

![Forge V2.0 的前瞻式预测调度与 Semi-Async 执行时序](/assets/img/posts/minimax-forge-v2-rl-infra/fig-01-semi-async-timeline.svg)

### 2.1 为什么 RL 调度可以前瞻预测，而不是被动响应？

很多开源 RL 框架在做 P/D 分离时，直接照搬在线 Serving 的扩缩容逻辑：监控当前 Prefill 队列长度或 TTFT，等队列堆高了再触发实例角色切换。但在线推理之所以只能被动响应，是因为外部用户的到达时间、输入长度和停顿间隔完全不可控。

**RL Rollout 是一个完全封闭、全局受控的系统**：
- 总并发由调度器自己设定；
- 每条轨迹当前跑到第几轮、正在沙箱里执行哪类工具、已经累积了多少历史 Token，系统全部掌握；
- 一旦工具返回，轨迹要么立刻发起下一轮推理，要么直接结束退出（哪怕是模拟用户轮次也是瞬发触发，没有人类思考等待）。

因此，未来几十秒内的 Prefill / Decode 算力需求完全可以被提前算出来。Forge V2.0 在 AFlow 中维护一张 **Global Session Table**，用 Model-Based 预测器估算每个在途会话的剩余工具耗时 $\hat{t}_{\mathrm{tool}}$ 与工具返回长度 $\hat{L}_{\mathrm{obs}}$，每 **5 秒** 上报给 Forge RL Scheduler。调度器结合在线维护的 Prefill / Decode Profile 表，在未来前瞻窗口 $W$ 内求解净收益：

$$\Delta \text{Gain}(r_{\mathrm{new}}) = \text{Throughput}\big(\hat{\lambda}_P(W), \hat{\lambda}_D(W), r_{\mathrm{new}}\big) - \text{Throughput}\big(\hat{\lambda}_P(W), \hat{\lambda}_D(W), r_{\mathrm{cur}}\big) - C_{\mathrm{switch}}(r_{\mathrm{cur}} \to r_{\mathrm{new}})$$

只有当候选 P/D 配比 $r_{\mathrm{new}}$ 在前瞻窗口内的净吞吐增益超过阈值时，才提前触发切换。

这套前瞻调度能跑出正收益，前提是切换开销 $C_{\mathrm{switch}}$ 必须极小。Forge 在启动期就为 Prefill 和 Decode 两种角色**在预留虚拟地址空间内提前捕获好全部计算图、运行状态和元数据**，运行期只通过虚拟内存映射把物理显存按需绑给当前活跃角色——从而把 2.74T 模型的**原地 P/D 热切换压缩到 5–10 秒**（几乎只剩不同并行切分间不可避免的权重通信与 Reshard 时间）。实测相比固定 P/D 配比和滞后式被动切换，有效吞吐分别提升 **51%** 和 **13%** [1, 2]。

### 2.2 Semi-Async + Fast MegaEngine：如何不靠死等也不靠大常驻池消灭长尾？

在 Partial Rollout（Windowed-FIFO）机制下，即使做了前瞻 P/D 调配，仍然挡不住极少数超长慢轨迹的拖累：一旦最慢的那条未完成轨迹卡在 FIFO 窗口头部，后面已经跑完的整批 Prompt Group 全被堵住无法发车进训练；同时，跨多轮迭代还没跑完的超长轨迹自身还会累积严重的 off-policy 偏差。

传统的两种极端做法都有硬伤：
- **纯共卡混部**：切入训练前必须暂停所有未完成轨迹，长尾轨迹在训练期间寸步难行，下轮还得重来 Reprefill；
- **纯训推分离全异步**：算力按固定比例写死，负载波动时算力利用率低，全局 off-policy 上界也难以收敛。

Forge 的 **Semi-Async** 方案取了两者之长：大盘绝大部分节点保持训推共卡；在切入 Trainer 期间，只留出极少量算力运行 **Fast MegaEngine**（在多教师蒸馏 OPD 场景下更省卡——直接把打分任务进入尾声的闲置 Expert 节点原地热切换为 Fast MegaEngine），让未完结的长尾轨迹在训练期持续推进工具调用与解码。

调度优先级公式同时看两个维度——**预测剩余工作量**与**窗口阻塞度**：

```python
# Forge 长尾快车道调度优先级示意（概念模型）
def fast_lane_priority(session, fifo_head_group, group_remaining):
    blocking_score = 0.0
    if session.group_id == fifo_head_group:
        blocking_score += 10.0  # 卡在 FIFO 窗口队头，阻塞后续多组已完成样本
    if group_remaining[session.group_id] == 1:
        blocking_score += 5.0   # 本 Prompt Group 仅剩最后一条未完成轨迹
    pred_tail_cost = session.pred_rem_turns * (session.pred_decode_ms + session.pred_tool_ms)
    return blocking_score + alpha * pred_tail_cost
```

在底层推理核上，常规高吞吐推理引擎针对大 Batch 优化，小 Batch 长尾解码时跨进程调度与同步开销占比极高。Fast MegaEngine 为 M4 实现了**支持动态多 Batch 并发的持久化 Megakernel 与静态计算图**，将稀疏注意力（MSA2）、MoE 与 DSpark 投机解码融为一体。在 DSpark 接受长度为 5 时，单请求解码速度超过 **835 tok/s**，32 并发总吞吐达到 **5,150 tok/s** [2]，把长尾轨迹的推理时间砍掉了约 **60%**，端到端 Rollout 提速 **1.2×–1.3×**。

### 2.3 Checkpoint Service 与同源专家 Delta 热切换

在 MOPD（Multi-Teacher On-Policy Distillation）阶段，一次实验同时挂着 40 多个垂直领域专家模型给学生轨迹打分。各领域样本量极度倾斜，如果给每个专家独占固定机器，大部分实例长期空转；但如果共享实例时每次切专家都要从共享文件系统读 3T 权重，上百秒的磁盘加载停顿会把算力收益赔光。

Forge 的 **Checkpoint Service** 将“共享盘 / Host DRAM / HBM 多级存储”与“训推间权重格式转换、重分片”收拢到统一服务平面，并利用了一个很巧的数学事实：**所有 40+ 领域专家都是从同一个基座 Checkpoint 微调出来的，两两之间的权重差值 $\Delta W = W_{\mathrm{expert}} - W_{\mathrm{base}}$ 高度稀疏且幅值极小**。

- 预先计算并压缩各专家的权重 Delta 存入分布式内存池，**压缩后体积仅占完整权重的 1%–10%**；
- 算一笔传输账：完整 3T FP4 权重约 1.5 TB，哪怕走高速 RDMA 跨机拉取也要数十秒；而 1%–10% 的压缩 Delta 仅 **15–150 GB**，经 RDMA 拉取后直接在加速器上原地解压叠加，把 3T 模型的专家切换压到了 **10 秒以内**；
- 调度上区分两种模式：**常规模式**下只有候选专家队列明显长于当前常驻专家时才触发切换（摊薄切换成本）；一旦下一批训练 Batch 只差某几个未打分样本卡住窗口队头，立即切入**阻塞抢占模式**强行换入瓶颈专家。

---

## 3. 训推协同：双向 Bitwise 对齐与元数据反哺

独立预训练只要管好前向和反向；而 RL 训练消费的就是自己 Rollout 刚生成的轨迹。这层强耦合带来了两个方向的系统红利与挑战：一是两侧前向数值必须对齐，否则策略更新建立在沙子上；二是 Rollout 过程天然产出了大量结构元数据，可以直接喂给 Trainer 加速训练。

![Forge V2.0 的四条训推协同通道](/assets/img/posts/minimax-forge-v2-rl-infra/fig-02-train-infer-coopt.svg)

### 3.1 以 95.64% 端到端效率实现生产级 Bitwise 对齐

历史上训推前向之所以对不上，源于两层差异：一是算子层的融合方式、浮点归约顺序、舍入位置不同；二是推理侧会受动态 Batch 组成、Token 数、Prefill/Decode 分叉及 Prefix Cache 命中深度影响。很多团队不敢在生产环境开逐位一致（Bitwise Alignment），担心吞吐掉 20% 以上，只能靠算法侧打补丁（如 Truncated IS、Router Replay）。

Forge V2.0 把逐位一致做成了日常线上默认配置，工程拆解只有两步：
1. **先锁定单侧批次不变性（Batch Invariance）**：让训推各自在任意 Batch Size、Chunk 切分和并行布局下输出严格一致——例如 GEMM 固定 `split-k=1` 消除跨 CTA 归约顺序漂移，TP AllReduce 强制走固定二叉树归约。
2. **按耗时占比双向对齐模块，优先保护 Rollout**：因为 Rollout 占 RL 端到端墙钟时间的大头，**在 MoE 这类推理重头模块上，保留推理侧高度优化的 `MegaMoE` 核，让 Trainer 反过来调用它**；而在 `RMSNorm` 这类推理耗时占比极小的模块上，让推理去复刻训练实现，并通过手写融合算子摊薄 Layout 转换开销。同时确保两边共用完全一致的 Quantizer、量化字节排布，以及 Router / MSA2 Indexer 的 Top-K 选块逻辑。

实测效率非常亮眼（即使在同时开启 Fast MegaEngine 和 Tree-MSA 的复杂优化下）：

| 阶段 | 对齐后 / 未对齐 效率比 | 工程意义 |
|---|---|---|
| **Inference (Rollout)** | **97.25%** | 核心耗时大头仅损失 2.75% |
| **Training** | **87.50%** | 训练侧占比小，对总步长影响极微 |
| **End-to-End** | **95.64%** | 用 4.36% 吞吐换取零伪数值漂移，彻底省去反复排查底层精度的研发时间 |

### 3.2 Tree-MSA：重链优先前缀树消除多轮分叉冗余

在长程多轮 Agent 交互中，外部 Harness 的上下文改写或边界重分词（Retokenization）经常导致同一条轨迹的后续轮次与前序 Token ID 序列发生分叉。如果把每条分叉独立打包成样本，训练侧就会把长达数万 Token 的公共前缀重复算几十遍。

Forge V2.0 将 V1.0 的前缀合并扩展到了稀疏注意力架构 **Tree-MSA**：
- **重链优先展平（Heavy-Path-First Flattening）**：把同一轨迹的所有分支合并为一棵前缀树，展平为一维序列时**优先沿着节点数最多的最大子树（重链）向下遍历**。这样做有两个好处：一是每个分支可见的祖先前缀会被自然聚成极少数连续区间，避免稀疏 Tree Mask 碎片化；二是当超大前缀树超出单行 Packing 容量被迫拆分时，最长主干仍能完整留在同一行里，大幅减少公共前缀的重复拷贝。
- **底层并行与算子协同**：Context Parallelism（CP）不再按 Token 数量机械均分各卡，而是**按真实的可见注意力计算面积重新均衡各 Rank 负载**；稀疏注意力内核则提前将树形掩码预编译为跨层复用的执行计划，使其算力利用率逼近普通因果序列。

在 AutomationBench（即使 Baseline 已开启 V1 前缀合并，所有分叉均来自重分词）上，开启 Tree-MSA 后 Reward 曲线全程与 Baseline 重合，训练后段随着回复变长和分叉变密，单步训练提速达到 **1.77×** [1, 2]。

### 3.3 Rollout-Driven EPLB：用本步精确路由指导专家负载均衡

对于 2.74T 规模的稀疏 MoE 模型，专家负载倾斜会同时拖慢训练和推理。预训练做 EPLB（Expert Parallelism Load Balancing）只能拿历史 Step 的统计去猜下一步；但 RL 有一个得天独厚的优势：**当前训练步消费的正是 Rollout 刚刚产出的那批轨迹，Rollout 顺手记录的逐 Token 专家路由就是本步 100% 精确的负载分布**。

Forge 利用这份现成元数据做了训推联动的 **Rollout-Driven EPLB**：
- **训练侧（两级动态均衡）**：Step 开始前，直接按本 Mini-Batch 的精确路由统计做一次跨节点 **Expert Shuffle**；Step 内逐层前向遇到局部热点时，再执行机内实时 **Expert Replication**——把热点专家权重流式拷进同机其他卡的**共享临时缓冲区**，算完本层立刻释放给下一层复用，**零常驻显存增量**。
- **推理侧（搭权重同步便车）**：每次 Step 同步新权重时，顺手按上一轮路由统计重排跨机专家映射与冗余副本槽位。

整套联动相比无 EPLB 基线，**训练效率提升 ~15%，Decode 吞吐提升 18%，小 EP 场景下 Prefill 提升 6%** [1, 2]。

### 3.4 Rollout Anchor Replay（RAR）与共享 Vision Encoder

- **为什么普通在线联合训练稳不住投机解码？** M4 推理靠轻量 Draft 模型 DSpark 提速。RL 期间主模型权重持续漂移，冻结的 DSpark 接受长度（EAL）会从 4.42 一路滑落到 4.23。令人意外的是，每步均匀采样全序列 Token 去联合微调 DSpark 几乎完全无效。排查后发现根因在于 **Anchor 分布严重偏斜**：真实 Rollout 时，Draft 总是在主模型**高熵位置**被拒绝，而每次被拒绝的位置恰好成为下一轮 Draft 的起点（Anchor）。全序列均匀采样把绝大部分监督预算浪费在了原本接受率就极高的低熵位置上。改成 **Rollout Anchor Replay（RAR）**——Rollout 记录真实发生投机的 Anchor 位置，训练只从这些记录点采样后，Coding RL 上的 EAL 全程稳稳锁在 **4.4–4.6**。
- **共享 Vision Encoder**：多模态 RL 中若冻结 ViT，朴素实现会把同一张图片在推理和训练各预处理+前向算两遍。在 EPD 分离架构下，Forge 把 Vision Encoder 拆成训推共用节点池：Rollout 算出的 ViT Embedding 直接写入全局存储池，供多轮 Prefill 和 Trainer 直接复用。这既省掉了训练侧 100% 的视觉重算，又把原图与 ViT 激活彻底清出训练 HBM，避免异构 ViT 计算打乱 PP 流水线平衡，端到端多模态 RL 吞吐提升 **5%–10%**。

---

## 4. 万卡容错与零闲置内存复用：HBM `holder` 与可抢占备机池

在万卡规模下，硬件 ECC 错误、RDMA 网卡挂死和进程 OOM 是每天的常态。RL 容错比预训练更难处理：Trainer 与 Rollout 对故障的容忍特性截然不同，且长程 Agent 轨迹已经在外部沙箱里跑了十几分钟，整作业重跑代价极大。

![Forge V2.0 的分级故障恢复与多级内存复用架构](/assets/img/posts/minimax-forge-v2-rl-infra/fig-03-storage-fault-tolerance.svg)

Forge 的容错体系沿着“状态损失最小 → 恢复代价最低 → 冗余资源不空转”三条线落地了四项关键机制：

1. **每 Iter 异步快照 + Host DRAM 动态反哺 Rollout**：每轮迭代结束后，Trainer 将模型与优化器状态异步持久化成快照，写盘与权重同步、Rollout 完全并行，不占训练关键路径，保证任意 Trainer 崩溃或整机宕机**最多回退 1 个 Iter**。更巧妙的是后续内存回收：一旦确认异步落盘完成，Host 内存中暂存的模型/优化器副本立即释放，**通过动态挂载直接移交给 Rollout 充当 L3 KV Cache 池**，彻底消灭训推交接期的主机内存闲置。
2. **HBM 常驻 `holder` 守护进程（~7 秒原地恢复推理）**：推理进程崩溃时，共享盘上的 Checkpoint 存的是旧步权重，若干等下一轮权重同步，这组卡本轮剩下的时间全废了。Forge 在每次权重同步后，由推理引擎把当前 HBM 权重的物理句柄交给本机常驻的轻量 `holder` 守护进程（仅持引用、零拷贝）。即使推理进程崩溃退出，当前步的权重依然稳留在 HBM 中；新进程原地拉起后向 `holder` 取回句柄，**约 7 秒恢复服务**（跨机重建则直接从 Checkpoint Service 内存平面走 RDMA 拉取，含故障探测全流程不超过 1 分钟）。恢复期间外部沙箱连接不断，在途轨迹带着已生成前缀自动切流到健康实例续写。
3. **基于底层健康监控的分级处置**：通过内部硬件健康系统精准区分偶发软件崩溃（原地重启 Worker，走上述快速恢复通道）与机器级硬件故障（不可纠正 ECC / RDMA 网卡异常，立即隔离坏机并由备机池换入新节点，无需重启整个训练作业）。
4. **可抢占备机池（零闲置热备）**：传统热备机平时白白空转。Forge 让备机池在无故障时全部作为低优先级 Rollout 节点参与采样，并贡献本机 DRAM 和 SSD 扩容全局存储池；一旦遇到高优任务抢占或任意 RL 作业坏机，备机秒级退出低优角色（原低优作业立刻将在途请求切流并保住已完成轨迹），经 RDMA 从 Checkpoint Service 拉取目标作业最新权重与状态顶替坏机。全集群有效无故障运行时间（ETTR）因此达到 **>96%** [1, 2]。

---

## 5. AFlow 网关解耦、CISPO / MOPD 与 FP4 RL 的数值细节

### 5.1 AFlow 三层架构与黑盒 Harness 接入

Forge V1.0 仅在代码层面隔离 Agent 逻辑，随着外部黑盒 Harness（Claude Code、Codex、OpenCode、MiniMax Code）以及跨软件桌面、3D 建模、攻防靶场等复杂环境不断接入，环境代码很快反过来耦合进 RL 引擎。Forge V2.0 将其彻底拆为独立的 **AFlow** 框架：

- **薄推理网关与 Sidecar 自动剥离**：AFlow 与 Forge 之间仅通过兼容标准 OpenAI / Anthropic API 的薄推理网关通信，外部 Harness 无需改代码，改一个 Base URL 即可开训，且训练与评测跑同一份任务配置。关键细节在于：黑盒 Harness 在主对话之外，内部常会自行发起上下文压缩（Compaction）或旁路总结请求；网关在转发时注入轨迹 ID 与采样预算，**自动区分哪些请求参与策略梯度更新、哪些仅作为旁路推理（Sidecar）**，避免把旁路提示词误当作策略动作污染训练。
- **三层抽象**：顶层用声明式配置描述任务（兼容 Harbor、Uni-Agent 与 AFlow 原生格式）；中层拆分为 `Agent`（包装黑/白盒策略）与 `Service`（将容器沙箱、虚拟桌面、数据库、判分器抽象为按需挂载的插件）；底层 Runtime 调度数百万有状态沙箱，并支持双 Agent 协作或红蓝攻防等共享沙箱拓扑。

### 5.2 两阶段后训练：Expert RL（CISPO）与 MOPD 合入

M4 后训练采用“**先并行训 28+ 个垂直领域专家 RL，再通过多教师在线蒸馏（MOPD）合入统一基座**”的路线。除了避免不同长度、沙箱与奖励尺度的任务互相打架，更深层的工程价值是**解耦各赛道的迭代节奏**：任意赛道训出更强专家可随时热替换旧专家进入下一轮合入，无需全盘重头再训。

单领域 Expert RL 继续采用自研的 **CISPO（Clipped IS-weight Policy Optimization）** 目标 [2]：

$$\mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}_{x,\;\{y_i\}_{i=1}^{G}\sim\pi_{\mathrm{roll}}}\left[\frac{1}{\sum_{i=1}^{G}|y_i|}\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}\operatorname{sg}\!\left[\min\big(r_{i,t}(\theta),\,c\big)\right] A_{i,t}\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})\right]$$

其中 $r_{i,t}(\theta)=\pi_\theta/\pi_{\mathrm{roll}}$。CISPO 按组内总 Token 数归一化（消除序列长度偏置），并对单侧截断后的重要性权重停掉梯度 $\operatorname{sg}[\cdot]$，仅用于重缩放策略梯度，在 Semi-Async 下非常稳定。在多档位思考开销（Reasoning Effort）控制上，MiniMax 发现**单罚思考长度会诱发 Reward Hacking**——模型会故意把单轮思考切得很短，转而疯狂增加工具调用轮数来凑长度；因此改为在组内低分位数基线上对“思考长度 + 交互轮数”做联合惩罚，并把最大扣分压在正负样本奖励差以内防止排序翻转。

**MOPD 合入**则直接复用同一套 CISPO 目标，仅把优势 $A_{i,t}$ 替换为裁剪后的教师与学生对数概率差：

$$A_{i,t}^{(d)} = \operatorname{clip}\!\Big(\log\pi_{E_d}(y_{i,t}\mid x,y_{i,<t}) - \log\pi_{\mathrm{roll}}(y_{i,t}\mid x,y_{i,<t}),\;-c_A^-,\,c_A^+\Big)$$

3T 规模下计算和传输全词表 Logits 代价极高，实测只在学生采样的 Token 上算对数概率差就足以稳定追平专家，且免去了外部 Reward 校验，超过 **97%** 的生成 Token 都能转化为有效梯度。针对 192K–512K 长程专家，从头全长跑 MOPD 会因早期动作细微偏差在多轮中滚雪球，导致后半段掉进专家未见过的分布外状态（**Context Drift**）；采用 **Staged Horizon Expansion**（先用 32K 短前缀收敛 80%+ 差距，仅耗 10%–15% 卡时，再按需扩到 64K/128K 补齐收尾动作），不到 **40%** 算力即可追平或略超专家上限。

### 5.3 FP4 RL 与优化器的三个隐蔽数值坑

即便在 BF16/FP8 环境下，Forge V2.0 在低精度 RL 与优化器上挖出的三个底层数值现象也非常值得记录：

![FP4 亚格点随机舍入与 On-Policy RL 优化器噪声过滤机制](/assets/img/posts/minimax-forge-v2-rl-infra/fig-04-fp4-optimizer-stability.svg)

1. **FP4 亚格点更新卡死与随机舍入（Stochastic Rounding）**：M4 从 1M 中训起即采用 QAT（路由专家与 MSA2 索引器用分块 FP4，注意力投影与共享专家用 FP8，反向用反量化 BF16 GEMM）。切入 RL 初期发现涨分极慢，逐层排查发现：RL 学习率很小，单步对 FP32 Master Weights 的更新量 $\delta w$ 小于 NVFP4 半个量化格宽度 $\Delta/2$，若从已量化权重冷启动并用最近舍入（RTN），同步给 Rollout 时 384 个路由专家的 4-bit 码字几乎不翻动。通过**加载高精度 SFT Master Weights 保留亚格点余量** + **权重同步时开启随机舍入（以概率 $\delta w/\Delta$ 跳入相邻格点，保证 $\mathbb{E}[Q(w+\delta w)]=w+\delta w$ 无偏）**，彻底打通了 FP4 RL 的有效更新。
2. **AdamW 的 $\varepsilon$ 不能照搬预训练的 $10^{-15}$**：On-Policy 策略梯度中，每个位置只有被采中的 1 个词带有直接监督信号，其余约 20 万个未采样词表行仅带有极微弱的 Softmax 残差。沿用预训练/SFT 极小的 $\varepsilon=10^{-15}$ 时，更新项 $g/(\sqrt{v}+\varepsilon)$ 会把极微弱的背景残差按自身范数归一化成满额更新步长，长期累积引发词表和 Norm 漂移以及复读循环。将 $\varepsilon$ 抬高到残差噪声与真实梯度的窗口之间（如 $1\times 10^{-7}$），即可由分母干净滤除背景噪声。
3. **Muon 动量 $\beta$ 在 Semi-Async MOPD 下的过冲**：M4 用 Muon 更新二维主干权重，但 Muon 每步固定正交更新范数，默认动量 $\beta=0.95$ 在动态偏移的 Semi-Async MOPD 分布下惯性过大且易放大系统性偏差——一旦过冲掉进退化分布，在线蒸馏缺乏离线拉回梯度。将动量降至 $\beta=0.80$（叠加内置 Nesterov Lookahead 后当步梯度已占 74% 方差能量），成功消除早期过冲，稳态专家–学生 logprob 差距从 $-0.060$ 收敛至 $-0.048$ [1, 2]。

---

## 6. 对中小规模 veRL 集群的工程启发

万卡 3T 集群与中小规模集群（例如我们在 [128×H20 集群上基于 veRL × SGLang × Mooncake 的异步 RL 实践](/ai-infra-interview/projects/#sec-rl)）在硬件量级上相差两个数量级，但底层矛盾高度同源。跳出具体集群规模，Forge V2.0 有四条经验可以直接嫁接到百卡级 veRL 体系里：

1. **共性验证了 Semi-Async 与异步存储底座的方向**：我们在 128×H20（Qwen3.5-35B 混合架构）上通过“64 卡 Hybrid 两阶段回收（<15s 释放 72GB+ 显存）+ 64 卡 Standalone 经 Mooncake 零重算接管尾组”，将单步耗时从 205s 压到 178s（有效吞吐 +15.2%，切换重算 −65%）；并用合并单次 Preload 把异步 Checkpoint 主线程停顿从 1018s 压到 1.17s。Forge V2.0 在万卡规模上依然坚持大盘共卡 + 少量长尾快车道 + 统一 RDMA 内存平面，说明这条演进路线在百卡和万卡上完全一致。
2. **给路由器补上“窗口阻塞度”信号**：目前我们的 `ConductorLoadBalancer` 主要看当前 `inflight` 与 ZMQ 本地块命中分数；参考 Forge 的前瞻思路，可以直接复用 `AgentLoopManager` 掌握的轮次、工具类型和 `TransferQueue` 组齐度，优先把 Group 最后一条在途轨迹或阻塞队头的慢轨迹导向低并发专属副本，从而压低静态 Standalone 常驻池的配比，把更多卡时还给训练。
3. **把 HBM `holder` 和 Host DRAM 反哺做成标配**：我们的 `async_checkpoint_batch.py` 已经走通了本地盘暂存与后台异步写盘，确认落盘后释放的 Host 内存完全可以动态还给 SGLang HiCache L2；同时在单机侧加一个极轻量的 HBM IPC 句柄托管进程，就能把推理 Worker 崩溃后的恢复耗时从几十秒压到十秒内。
4. **低侵入收获 MoE 与低精度红利**：在 MoE 模型上让 Rollout 顺手带回逐层专家命中计数指导 Trainer 均衡，在开启低精度 RL 时重点核查 Stochastic Rounding 与 AdamW $\varepsilon$ 配置，都是改动极小、但收益和稳定性回报极高的工程动作。

---

## 参考资料

1. [MiniMax — Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)（2026-12-04）
2. [知乎 — MiniMax Forge 钟鱼关于 M4 RL Infra 与算法的技术解析](https://www.zhihu.com/question/2112081389369806955/answer/2112273328207564961)（2026-12）
3. [MiniMax M4: 算力约束下的智能前沿](https://www.minimax.io/blog/m4) · [MiniMax-M4 GitHub](https://github.com/MiniMax-AI/MiniMax-M4)（2026-12）
4. [MiniMax — Forge V1.0: Scalable Agent RL Framework and Algorithm](https://www.minimax.io/blog/forge-scalable-agent-rl-en-1779896141)
5. [站内延伸阅读 — 128 卡 veRL × SGLang × Mooncake 异步 RL 架构与源码笔记](/ai-infra-interview/projects/#sec-rl)
