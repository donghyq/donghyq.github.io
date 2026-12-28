---
layout: post
title: "MiniMax Forge V2.0：万卡 Agent RL 基础设施"
date: 2026-12-11 22:10:00 +0800
categories: [LLM Infra, RL]
tags: [rl-infra, agentic-rl, minimax, forge, verl, sglang, mooncake, fp4]
description: "拆解 MiniMax M4 背后的预测式调度、长尾轨迹加速、训推逐位对齐与万卡容错设计。"
math: true
toc: true
---

## 太长不看（TL;DR）

2026 年 12 月 4 日，MiniMax 发布了 2.74T 参数（66B 激活）、1M 上下文的开源基座模型 MiniMax M4，同时公开了支撑其大规模后训练的 RL 基础设施 **Forge V2.0**。在万卡级集群上，研发团队每天并行运行几十组领域专家 RL 与多教师在线蒸馏（MOPD）实验，RL 算力投入达到预训练的 20%。

Forge V2.0 主要围绕**训练稳定性、RL 数值正确性、单卡有效吞吐**三个问题做了改造，核心改动可以归结为五点：

1. **RL 调度不必像在线 Serving 那样被动响应，可以基于全局状态提前预测。** 调度器掌握每条轨迹的当前轮次、工具状态和上下文长度，每 5 秒预测一次未来负载，提前完成 Prefill/Decode 原地热切换。
2. **纯混部和纯分离都容易被多轮长尾拖慢，Semi-Async 搭配独立低延迟推理节点是更稳的折中。** 绝大部分节点保持训推共卡，训练窗口内只切出极少量算力跑多 Batch 持久化融合核 **Fast MegaEngine**，专门推进卡在 FIFO 队头或组内最后一条的慢轨迹。
3. **训推逐位对齐（Bitwise Alignment）不必牺牲 20% 推理吞吐。** 核心原则是优先保护耗时占大头的 Rollout：MoE 这类重算子让 Trainer 反过来调用推理核 `MegaMoE`，RMSNorm 等轻量算子则让推理对齐训练，在系统侧直接消除前向数值偏差。
4. **Rollout 刚跑出的精确元数据，可以直接给本步 Trainer 用。** 逐 Token 专家路由驱动本步 MoE 负载均衡（Rollout-Driven EPLB），多轮分叉用前缀树合并（Tree-MSA），投机解码 Draft 模型也只在真实被拒绝的高熵位置上训练（RAR）。
5. **万卡容错的目标是状态损失尽量小、恢复代价尽量低、备机平时不空转。** 通过每步异步快照限制回退步数、本机常驻 `holder` 进程托管 HBM 句柄实现推理秒级原地恢复，同时把快照释放后的 Host DRAM 复用为 L3 KV 池，备机无故障时也参与低优先级采样。

### Forge V2.0 核心子系统与实测指标一览

| 子系统模块 | 解决的问题 | 关键工程机制 | 公开实测数据 |
|---|---|---|---|
| **Predictive Rollout Scheduling** | 迭代初期集中 Reprefill 的瞬时高峰与中段 P/D 配比波动 | AFlow 全局会话表每 5s 预测工具耗时与返回长度；启动期预留虚拟地址捕获双计算图，5–10s 原地热切 P/D | Rollout 有效吞吐比固定 P/D **+51%**，比被动切换 **+13%** |
| **Semi-Async + Fast MegaEngine** | 长程多轮慢轨迹堵住 FIFO 窗口队头与切换屏障 | 主集群共卡切入训练，少量算力（或 OPD 闲置专家节点）跑融合稀疏注意力、MoE 与 DSpark 的持久化 Megakernel | 单流 **>835 tok/s**，32 并发 **5,150 tok/s**；长尾耗时 **−60%**，端到端 **1.2×–1.3×** |
| **Checkpoint Service & Delta 热切** | 40+ 领域教师专家在 MOPD 中独占实例导致算力空转 | 多级存储统一管理权重与重分片；同源基座专家权重差值 Delta 压缩至 1%–10%，RDMA 拉取后卡上解压 | 3T 规模专家切换耗时 **<10s** |
| **训推逐位对齐（Bitwise Alignment）** | 训推前向数值偏差干扰策略梯度、排障成本高 | `split-k=1` GEMM + 固定树 AllReduce 保批不变性；MoE 训调推，RMSNorm 推调训 | 推理效率 **97.25%**，训练 **87.50%**，端到端 **95.64%** |
| **Tree-MSA & Rollout-Driven EPLB** | 重分词/改写导致前缀重复计算；3T MoE 专家负载倾斜 | 重链优先前缀树展平 + 按可见注意力计算量均衡 CP；Rollout 精确路由驱动训练跨机 Shuffle 与机内临时副本 | Tree-MSA 后段训练 **1.77×**；EPLB 训练 **+15%**，Decode **+18%** |
| **分层容错与可抢占备机池** | 万卡级软硬件故障打断长程沙箱轨迹、热备机平时闲置 | 每 Iter 异步快照（回退 ≤1 Iter）+ Host DRAM 复用为 L3 KV + HBM `holder` 原地恢复 + 备机跑低优采样 | Rollout 原地恢复 **~7s**；集群 **ETTR > 96%**；MFU **35%–44%**；TPM/chip **7.5M–14.5M** |

---

## 1. 全局架构：从代码隔离到万卡平台分层

在 Forge V1.0（支撑 MiniMax M2.5）阶段，核心目标是跑通黑盒和白盒 Agent 的端到端强化学习。进入 M4 时代，模型参数放大到 2.74T、上下文拉长到 1M、并发沙箱达到数百万级别，单靠代码层面的模块化已经撑不住。

Forge V2.0 把整套系统拆成了五个独立模块层：

![Forge V2.0 总体系统架构](/assets/img/posts/minimax-forge-v2-rl-infra/fig-00-forge-overall.svg)

最上层是 **Agent 执行层（AFlow）**。它从 RL 引擎中独立拆出，通过标准 OpenAI / Anthropic 协议的推理网关对接 Claude Code、Codex、OpenCode、MiniMax Code 等外部 Harness，统一管理海量有状态容器与沙箱。

中间是**全局调度层**。`Predictive RL Scheduler` 负责 P/D 角色热切、长尾路由和故障换机，`Expert Scheduler` 负责 MOPD 多专家的时分复用。

算力主体是**主集群共卡算力池**。它延续 `Colocated Rollout & Trainer + Partial Rollout` 架构，推理侧采用 **EPD（Encode–Prefill–Decode）三分离**。其中 Vision Encoder 独立成池供推理和训练共用，Decode 侧再细分常规高吞吐池和低延迟 `Fast MegaEngine`。

下面是**统一状态与存储层**。`Checkpoint Service` 统一管理共享盘、分布式 Host DRAM 和 HBM 之间的权重重分片与传输。分布式存储池同时承载 `Vision Embeddings`、`Global KV Cache (L3)` 和 `Weights & Delta States`。

最后是**可抢占备机池（Standby Pool）**。为了不让热备机平时空转，无故障时备机全部作为低优先级 Rollout 节点参与采样，同时贡献本机 DRAM 和 SSD 扩容共享存储池。

---

## 2. 预测式调度：Predictive Scheduling 与 Semi-Async

多轮 Agent RL 的推理负载在单次迭代内波动很大。迭代刚开始，权重刚更新，上一轮 KV Cache 全部作废，所有在途轨迹同时涌入，形成集中 Reprefill 的瞬时高峰。

到了迭代中段，多轮工具陆续返回，Prefill 和 Decode 的最优算力配比持续变化。进入迭代末尾，少数要调 5–10 轮工具的慢轨迹拉出长尾，后段并发掉下来，算力开始空转。

![Forge V2.0 的预测式调度与 Semi-Async 执行时序](/assets/img/posts/minimax-forge-v2-rl-infra/fig-01-semi-async-timeline.svg)

### 2.1 Predictive Rollout Scheduling：用全局状态预测替代被动响应

很多开源 RL 框架做 P/D 分离时，直接照搬在线 Serving 的扩缩容逻辑：监控当前 Prefill 队列长度或 TTFT，等队列堆高了再切换角色。在线推理只能被动响应，是因为外部用户的到达时间、输入长度和停顿间隔都不可控。

RL Rollout 是一个封闭、全局受控的系统。总并发由调度器自己定；每条轨迹跑到第几轮、沙箱里在调哪类工具、已经攒了多少历史 Token，系统全都知道。而且工具一旦返回，轨迹要么立刻发起下一轮推理，要么直接退出，没有人类思考停顿。

因此，未来几十秒的 Prefill / Decode 算力需求可以提前算出来。AFlow 维护一张 **Global Session Table**，用 Model-Based 预测器估算每个在途会话的剩余工具耗时与返回长度，每 **5 秒** 上报给 Forge RL Scheduler。调度器对照在线维护的 Prefill / Decode Profile 表，估算候选 P/D 配比在未来窗口内的吞吐收益，并扣掉切换开销。只有净收益超过阈值，才提前触发切换。

这套预测调度能跑出正收益，前提是切换开销够小。Forge 在启动期就为 Prefill 和 Decode 两种角色，在预留虚拟地址空间内提前捕获好全部计算图、运行状态和元数据。运行期只通过虚拟内存映射把物理显存按需绑给当前活跃角色，把 2.74T 模型的**原地 P/D 热切换压到了 5–10 秒**，几乎只剩不同并行切分间不可避免的权重通信与 Reshard 时间。

实测下来，这套方案比固定 P/D 配比有效吞吐提升 **51%**，比滞后式被动切换提升 **13%**。

### 2.2 Semi-Async + Fast MegaEngine：专跑长尾慢轨迹的低延迟引擎

在 Partial Rollout（Windowed-FIFO）机制下，即使做了预测式 P/D 调配，还是挡不住极少数超长慢轨迹的拖累。只要最慢那条未完成轨迹卡在 FIFO 窗口头部，后面已经跑完的整批 Prompt Group 全被堵住进不了训练。同时，跨多轮迭代还没结束的超长轨迹自身也会累积严重的 off-policy 偏差。

传统的两种极端做法各有短板。纯共卡混部在切入训练前必须暂停所有未完成轨迹，慢轨迹在训练期间只能干等，下轮还得重新 Reprefill。纯训推分离全异步则把算力比例写死，负载波动时利用率低，全局 off-policy 上界也难控。

Forge 的 **Semi-Async** 取了两者之长。绝大部分节点保持训推共卡；切入 Trainer 期间，只留极少量算力跑 **Fast MegaEngine**，让未完结的长尾轨迹在训练期继续推进工具调用和解码。在多教师蒸馏 OPD 场景下还能更省卡：直接把打分任务进入尾声的闲置 Expert 节点原地热切换为 Fast MegaEngine。

挑选哪些慢轨迹交给 Fast MegaEngine 加速时，调度器主要看两个维度。一是**预测剩余工作量**，综合剩余轮次以及预计的解码和工具耗时，优先拉起最拖后腿的长轨迹。二是**窗口阻塞度**，如果某条轨迹正好卡在 FIFO 窗口队头挡住了后面已完成的样本，或是所在 Prompt Group 里仅剩的最后一条，优先级会明显抬高。

底层推理核也专门针对小 Batch 做了重写。常规高吞吐引擎面向大 Batch 优化，小 Batch 长尾解码时跨进程调度和同步开销占比很高。Fast MegaEngine 为 M4 实现了支持动态多 Batch 并发的持久化 Megakernel 与静态计算图，把稀疏注意力（MSA2）、MoE 和 DSpark 投机解码融为一体。在 DSpark 接受长度为 5 时，单请求解码速度超过 **835 tok/s**，32 并发总吞吐达到 **5,150 tok/s**，长尾推理耗时缩短约 **60%**，端到端 Rollout 提速 **1.2×–1.3×**。

### 2.3 Checkpoint Service 与同源专家 Delta 热切换

在 MOPD（Multi-Teacher On-Policy Distillation）阶段，一次实验同时挂着 40 多个垂直领域专家模型给学生轨迹打分。各领域样本量极度倾斜。如果每个专家独占固定机器，大部分实例长期空转；但如果共享实例，每次切专家都从共享盘读 3T 权重，上百秒的加载停顿会把算力收益赔回去。

Forge 的 **Checkpoint Service** 把“共享盘 / Host DRAM / HBM 多级存储”和“训推间权重格式转换、重分片”整合到了同一套服务里。因为这 40 多个专家都从同一个基座 Checkpoint 微调而来，两两之间的权重差值 $\Delta W = W_{\mathrm{expert}} - W_{\mathrm{base}}$ 高度稀疏且幅值很小。

系统提前把各专家的权重 Delta 压缩存入分布式内存池，**压缩后体积只有完整权重的 1%–10%**。算一笔传输量：完整 3T FP4 权重约 1.5 TB，走高速 RDMA 跨机拉取也要数十秒；1%–10% 的压缩 Delta 只有 **15–150 GB**，RDMA 拉取后在卡上原地解压叠加，把 3T 专家切换压到了 **10 秒以内**。

调度上区分两种模式。常规模式下，只有候选专家队列明显长于当前常驻专家时才切换，用来摊薄切换成本。一旦下一批训练 Batch 只差几个未打分样本卡住窗口队头，就切入**阻塞抢占模式**，强行换入瓶颈专家。

---

## 3. 训推协同：逐位对齐与 Rollout 元数据复用

独立预训练只要管好前向和反向，RL 训练消费的却是自己 Rollout 刚生成的轨迹。这种强耦合带来两件事：一是训推两侧的前向数值必须对齐，否则策略梯度会受前向偏差干扰；二是 Rollout 顺手记录的路由、Anchor 等元数据，可以直接给本步 Trainer 加速。

![Forge V2.0 的四条训推协同通道](/assets/img/posts/minimax-forge-v2-rl-infra/fig-02-train-infer-coopt.svg)

### 3.1 以 95.64% 端到端效率实现生产级 Bitwise 对齐

历史上训推前向对不上，原因在两层。一是算子层的融合方式、浮点归约顺序和舍入位置不同；二是推理侧会受动态 Batch 组成、Token 数、Prefill/Decode 分叉及 Prefix Cache 命中深度影响。很多团队不敢在生产开逐位一致（Bitwise Alignment），怕吞吐掉 20% 以上，只能靠算法侧打补丁（如 Truncated IS、Router Replay）。

Forge V2.0 把逐位一致做成了线上默认配置，分两步落地。

第一步是**先锁定单侧批次不变性（Batch Invariance）**。让训推各自在任意 Batch Size、Chunk 切分和并行布局下输出严格一致：例如 GEMM 固定 `split-k=1` 消除跨 CTA 归约顺序漂移，TP AllReduce 强制走固定二叉树归约。

第二步是**按模块耗时占比决定对齐方向，优先保护 Rollout**。Rollout 占 RL 端到端墙钟时间的大头，所以在 MoE 这类推理重头模块上，保留推理侧高度优化的 `MegaMoE` 核，让 Trainer 反过来调它。在 `RMSNorm` 这类推理耗时占比极小的模块上，让推理复刻训练实现，并通过手写融合算子摊薄 Layout 转换开销。同时确保两边共用完全一致的 Quantizer、量化字节排布，以及 Router / MSA2 Indexer 的 Top-K 选块逻辑。

即便同时开启 Fast MegaEngine 和 Tree-MSA，对齐后的实测效率依然很高：

| 阶段 | 对齐后 / 未对齐 效率比 | 工程意义 |
|---|---|---|
| **Inference (Rollout)** | **97.25%** | 核心耗时大头仅损失 2.75% |
| **Training** | **87.50%** | 训练侧占比小，对总步长影响很小 |
| **End-to-End** | **95.64%** | 仅损失 4.36% 吞吐，消除训推前向数值偏差，省去大量排查底层精度的研发时间 |

### 3.2 Tree-MSA：前缀树合并消除多轮分叉重算

长程多轮 Agent 交互里，外部 Harness 的上下文改写或边界重分词（Retokenization），经常让同一条轨迹的后续轮次与前序 Token ID 发生分叉。如果把每条分叉独立打包成样本，训练侧就会把数万 Token 的公共前缀重复算几十遍。

Forge V2.0 把 V1.0 的前缀合并扩展到了稀疏注意力架构 **Tree-MSA**。核心做法是**重链优先展平（Heavy-Path-First Flattening）**：把同一轨迹的所有分支合并为一棵前缀树，展平为一维序列时优先沿着节点数最多的最大子树（重链）向下遍历。这样做有两个好处：每个分支可见的祖先前缀会被自然聚成极少数连续区间，避免稀疏 Tree Mask 碎片化；而且超大前缀树超出单行 Packing 容量被迫拆分时，最长主干仍能留在同一行里，大幅减少公共前缀拷贝。

底层并行和算子也做了配合。Context Parallelism（CP）改为**按每个位置实际可见的注意力计算量重新均衡各 Rank 负载**，不再按 Token 数量机械均分。稀疏注意力内核则提前把树形掩码预编译为跨层复用的执行计划，让算力利用率逼近普通因果序列。

在 AutomationBench 上（Baseline 已开启 V1 前缀合并，所有分叉均来自重分词），开启 Tree-MSA 后 Reward 曲线全程与 Baseline 重合。训练后段随着回复变长和分叉变密，单步训练提速达到 **1.77×**。

### 3.3 Rollout-Driven EPLB：用本步精确路由指导专家负载均衡

对于 2.74T 规模的稀疏 MoE 模型，专家负载倾斜会同时拖慢训练和推理。预训练做 EPLB（Expert Parallelism Load Balancing）只能拿历史 Step 的统计去猜下一步。但在 RL 里，当前训练步消费的正是 Rollout 刚产出的这批轨迹，Rollout 顺手记下的逐 Token 专家路由，就是本步 100% 精确的负载分布。

Forge 利用这份现成元数据做了训推联动的 **Rollout-Driven EPLB**。

训练侧采用两级动态均衡。Step 开始前，直接按本 Mini-Batch 的精确路由统计做一次跨节点 **Expert Shuffle**。Step 内逐层前向遇到局部热点时，再执行机内实时 **Expert Replication**：把热点专家权重流式拷进同机其他卡的共享临时缓冲区，算完本层立刻释放给下一层复用，不增加常驻显存占用。

推理侧则顺手随权重同步更新。每次 Step 同步新权重时，按上一轮路由统计重排跨机专家映射与冗余副本槽位。整套联动相比无 EPLB 基线，**训练效率提升 ~15%，Decode 吞吐提升 18%，小 EP 场景下 Prefill 提升 6%**。

### 3.4 Rollout Anchor Replay（RAR）与共享 Vision Encoder

**Rollout Anchor Replay（RAR）** 解决的是在线微调投机解码失效的问题。M4 推理靠轻量 Draft 模型 DSpark 提速。RL 期间主模型权重持续更新，冻结的 DSpark 接受长度（EAL）会从 4.42 降到 4.23。但实践发现，每步均匀采样全序列 Token 去联合微调 DSpark 几乎没用。

排查后的根因在于 **Anchor 分布严重偏斜**。真实 Rollout 时，Draft 总是在主模型**高熵位置**被拒绝，而每次被拒绝的位置恰好成为下一轮 Draft 的起点（Anchor）。全序列均匀采样把绝大部分监督预算浪费在了接受率本来就极高的低熵位置上。改成 **RAR** 后，Rollout 记录真实发生投机的 Anchor 位置，训练只从这些点采样，Coding RL 上的 EAL 全程稳定在 **4.4–4.6**。

**共享 Vision Encoder** 则用来消除多模态视觉重算。多模态 RL 若冻结 ViT，朴素实现会把同一张图在推理和训练各预处理并前向算两遍。在 EPD 分离架构下，Forge 把 Vision Encoder 拆成训推共用节点池：Rollout 算出的 ViT Embedding 直接写入全局存储池，供多轮 Prefill 和 Trainer 复用。这省掉了训练侧 100% 的视觉重算，也让原图与 ViT 激活不再占用训练侧 HBM，避免异构 ViT 计算打乱 PP 流水线平衡，端到端多模态 RL 吞吐提升 **5%–10%**。

---

## 4. 万卡容错与内存复用：HBM `holder` 与可抢占备机池

在万卡规模下，硬件 ECC 错误、RDMA 网卡挂死和进程 OOM 是每天的常态。RL 容错比预训练更棘手：Trainer 与 Rollout 对故障的容忍特性不同，且长程 Agent 轨迹已经在外部沙箱里跑了十几分钟，整作业重跑代价极大。

![Forge V2.0 的分级故障恢复与多级内存复用架构](/assets/img/posts/minimax-forge-v2-rl-infra/fig-03-storage-fault-tolerance.svg)

Forge 的容错围绕三个目标展开：故障后状态损失尽量小、恢复动作代价尽量低、备用资源平时不空转。具体落地了四项机制。

**每 Iter 异步快照与 Host DRAM 回收复用**。每轮迭代结束后，Trainer 把模型与优化器状态异步持久化成快照。写盘与权重同步、Rollout 完全并行，不占训练关键路径，保证任意 Trainer 崩溃或整机宕机**最多回退 1 个 Iter**。异步落盘确认完成后，Host 内存中暂存的模型和优化器副本会立刻释放，通过动态挂载交给 Rollout 充当 L3 KV Cache 池，避免主机内存在训推切换后闲置。

**HBM 常驻 `holder` 守护进程（~7 秒原地恢复推理）**。推理进程崩溃时，共享盘上的 Checkpoint 存的是旧步权重，等下一轮同步的话这组卡本轮就全废了。Forge 在每次权重同步后，由推理引擎把当前 HBM 权重的物理句柄交给本机常驻的轻量 `holder` 守护进程（仅持引用、零拷贝）。推理进程崩溃退出后，当前步权重依然留在 HBM 中；新进程原地拉起向 `holder` 取回句柄，**约 7 秒恢复服务**。跨机重建则直接从 Checkpoint Service 内存池走 RDMA 拉取，含故障探测全流程不超过 1 分钟。恢复期间外部沙箱连接不断，在途轨迹带着已生成前缀自动切流到健康实例续写。

**按故障类型分级处置**。内部硬件健康系统会区分偶发软件崩溃和机器级硬件故障。软件崩溃直接原地重启 Worker 走快速恢复；不可纠正 ECC 或 RDMA 网卡异常则立即隔离坏机，由备机池换入新节点，无需重启整个训练作业。

**可抢占备机池**。传统热备机平时白白空转。Forge 让备机池在无故障时全部作为低优先级 Rollout 节点参与采样，并贡献本机 DRAM 和 SSD 扩容全局存储池。一旦遇到高优任务抢占或任意 RL 作业坏机，备机秒级退出低优角色（原低优作业立刻把在途请求切流并保住已完成轨迹），经 RDMA 从 Checkpoint Service 拉取目标作业最新权重和状态顶替坏机。全集群有效无故障运行时间（ETTR）因此达到 **>96%**。

---

## 5. AFlow 网关解耦、CISPO / MOPD 与 FP4 RL 数值细节

### 5.1 AFlow 三层架构与黑盒 Harness 接入

Forge V1.0 只在代码层面隔离 Agent 逻辑。随着 Claude Code、Codex、OpenCode、MiniMax Code 等外部黑盒 Harness，以及跨软件桌面、3D 建模、攻防靶场等复杂环境不断接入，环境代码很快反过来耦合进 RL 引擎。Forge V2.0 将其拆成了独立的 **AFlow** 框架。

AFlow 与 Forge 之间只通过兼容标准 OpenAI / Anthropic API 的**轻量推理网关**通信。外部 Harness 无需改代码，改一个 Base URL 就能开训，训练和评测也跑同一份任务配置。这里有个关键细节：黑盒 Harness 在主对话之外，常会自行发起上下文压缩（Compaction）或旁路总结请求。网关转发时注入轨迹 ID 与采样预算，**自动区分哪些请求参与策略梯度更新、哪些只是旁路推理（Sidecar）**，避免把旁路提示词误当作策略动作污染训练。

内部结构上，AFlow 分成三层抽象：顶层用声明式配置描述任务（兼容 Harbor、Uni-Agent 与 AFlow 原生格式）；中层拆为 `Agent`（包装黑/白盒策略）和 `Service`（把容器沙箱、虚拟桌面、数据库、判分器抽象为按需挂载的插件）；底层 Runtime 调度数百万有状态沙箱，支持双 Agent 协作或红蓝攻防等共享沙箱拓扑。

### 5.2 两阶段后训练：Expert RL（CISPO）与 MOPD 合入

M4 后训练采用“**先并行训 28+ 个垂直领域专家 RL，再通过多教师在线蒸馏（MOPD）合入统一基座**”的路线。这样做不仅避免了不同长度、沙箱和奖励尺度的任务互相打架，另一个工程好处是**解耦各领域的迭代节奏**：任意领域训出更强专家都能随时替换旧专家进入下一轮合入，不用全盘重训。

单领域 Expert RL 继续采用自研的 **CISPO（Clipped IS-weight Policy Optimization）** 目标：

$$\mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}_{x,\;\{y_i\}_{i=1}^{G}\sim\pi_{\mathrm{roll}}}\left[\frac{1}{\sum_{i=1}^{G}|y_i|}\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}\operatorname{sg}\!\left[\min\big(r_{i,t}(\theta),\,c\big)\right] A_{i,t}\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})\right]$$

其中 $r_{i,t}(\theta)=\pi_\theta/\pi_{\mathrm{roll}}$。CISPO 按组内总 Token 数归一化（消除序列长度偏置），并对单侧截断后的重要性权重停掉梯度 $\operatorname{sg}[\cdot]$，只用来重缩放策略梯度，在 Semi-Async 下非常稳定。

在多档位思考开销（Reasoning Effort）控制上，MiniMax 发现**单罚思考长度会诱发 Reward Hacking**：模型会故意把单轮思考切得很短，转而疯狂增加工具调用轮数凑长度。因此改为在组内低分位数基线上对“思考长度 + 交互轮数”做联合惩罚，并把最大扣分压在正负样本奖励差以内，防止排序翻转。

**MOPD 合入**直接复用同一套 CISPO 目标，只是把优势 $A_{i,t}$ 换成裁剪后的教师与学生对数概率差：

$$A_{i,t}^{(d)} = \operatorname{clip}\!\Big(\log\pi_{E_d}(y_{i,t}\mid x,y_{i,<t}) - \log\pi_{\mathrm{roll}}(y_{i,t}\mid x,y_{i,<t}),\;-c_A^-,\,c_A^+\Big)$$

3T 规模下计算和传输全词表 Logits 代价太高。实测只在学生采样的 Token 上算对数概率差就足以稳定追平专家，而且免去了外部 Reward 校验，超过 **97%** 的生成 Token 都能转化为有效梯度。

针对 192K–512K 长程专家，从头全长跑 MOPD 会因早期动作细微偏差在多轮中滚雪球，后半段掉进专家没见过的分布外状态（**Context Drift**）。团队改用 **Staged Horizon Expansion**：先用 32K 短前缀收敛 80%+ 差距（只耗 10%–15% 卡时），再按需扩到 64K/128K 补齐收尾动作，不到 **40%** 算力就能追平或略超专家上限。

### 5.3 FP4 RL 与优化器的数值细节

除了架构与调度，Forge V2.0 在低精度训练和优化器上遇到的三个数值问题也很值得记下来：

![FP4 随机舍入与 On-Policy RL 优化器稳定性细节](/assets/img/posts/minimax-forge-v2-rl-infra/fig-04-fp4-optimizer-stability.svg)

**FP4 小学习率下权重几乎不更新：高精度起训 + 随机舍入（Stochastic Rounding）**。M4 从 1M 中训起采用 QAT：路由专家与 MSA2 索引器用分块 FP4，注意力投影与共享专家用 FP8，反向用反量化 BF16 GEMM。切入 RL 初期涨分很慢，逐层排查发现问题出在量化步长上。RL 学习率很小，单步对 FP32 Master Weights 的更新量 $\delta w$ 小于 NVFP4 半个量化格宽度 $\Delta/2$。如果从已量化权重冷启动并用最近舍入（RTN），同步给 Rollout 时 384 个路由专家的 4-bit 码字几乎不会跳格。

解决办法有两条：一是**加载高精度 SFT Master Weights 起训**，保留量化格点之间的微小余量（亚格点余量）；二是**权重同步量化时开启随机舍入**，以概率 $\delta w/\Delta$ 跳入相邻格点，保证 $\mathbb{E}[Q(w+\delta w)]=w+\delta w$ 无偏，让小步长更新能正常传到 Rollout 侧。

**AdamW 的 $\varepsilon$ 不能照搬预训练的 $10^{-15}$**。On-Policy 策略梯度中，每个位置只有被采中的 1 个词带有直接监督信号，其余约 20 万个未采样词表行仅带有极微弱的 Softmax 残差。沿用预训练/SFT 极小的 $\varepsilon=10^{-15}$ 时，更新项 $g/(\sqrt{v}+\varepsilon)$ 会把极微弱的背景残差按自身范数归一化成满额更新步长，长期累积引发词表和 Norm 漂移以及复读循环。把 $\varepsilon$ 抬高到残差噪声与真实梯度的窗口之间（如 $1\times 10^{-7}$），就能靠分母把背景噪声压住。

**Muon 默认动量 $\beta=0.95$ 在 Semi-Async MOPD 下惯性过大**。M4 用 Muon 更新二维主干权重。Muon 每步做正交化更新且更新范数固定，在 Semi-Async MOPD 这种样本分布持续偏移的场景下，默认动量 $\beta=0.95$ 历史惯性太大，容易把微弱的系统性偏差越放越大。一旦策略因为惯性走过头（过冲）掉进退化分布，在线蒸馏又没有离线数据把它拉回来，训练就会恶化。将动量降到 $\beta=0.80$ 后（叠加内置 Nesterov Lookahead，当步梯度占到 74% 的方差能量），早期走偏消失，稳态下专家与学生的 logprob 差距从 $-0.060$ 收敛至 $-0.048$。

---

## 6. 对中小规模 veRL 集群的工程启发

万卡 3T 集群与百卡级开源集群（例如 `veRL × SGLang × Mooncake` 异步 RL 架构）虽然规模差了两个数量级，遇到的问题却很相似。落到中小规模集群上，有四点可以直接借鉴。

**Semi-Async 与共享内存池在不同规模下都成立**。在百卡多轮 Agent RL（如 35B 混合架构）中，同样会遇到纯混部切换排空阻塞长尾，以及社区 `async_save` 多次入队引发慢盘背压的问题。采用“混部池两阶段快速释放显存 + 常驻推理池经 Mooncake 零重算接管尾组 + 合并预加载异步 Checkpoint”已经能显著缩短步长。Forge V2.0 在万卡规模上依然坚持主集群共卡、少量低延迟推理节点接管长尾和统一 RDMA 内存池，说明这条架构路线在不同规模下都走得通。

**给 KV 亲和路由器补上“窗口阻塞度”信号**。常规缓存路由主要看当前 `inflight` 负载与 ZMQ 本地块命中分数。参考 Forge 的预测思路，可以直接复用 `AgentLoopManager` 掌握的轮次、工具类型和每个 Prompt Group 还剩几条未完成，优先把 Group 最后一条在途轨迹或阻塞队头的慢轨迹导向低并发专属副本。这样能压低静态常驻推理池的算力占比，把更多卡时还给训练。

**引入 HBM `holder` 与 Host 内存回收复用**。异步 Checkpoint 后台写盘确认完成后，把释放出来的 Host Staging 内存动态还给 SGLang HiCache 充当外层 KV 池。同时在单机侧加一个极轻量的 HBM IPC 句柄托管进程，就能把推理 Worker 进程 OOM 或崩溃后的恢复耗时从几十秒压到十秒以内。

**低改动复用 MoE 路由统计并核查低精度配置**。在 MoE 模型上让 Rollout 顺手带回逐层专家命中计数指导 Trainer 均衡；开启低精度 RL 时重点检查 Stochastic Rounding 与 AdamW $\varepsilon$ 配置。这两处改动不大，但对吞吐和稳定性都很实用。

---

## 参考资料

- [MiniMax — Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)（2026-12-04）
- [知乎 — MiniMax Forge 钟鱼关于 M4 RL Infra 与算法的技术解析](https://www.zhihu.com/question/2112081389369806955/answer/2112273328207564961)（2026-12）
- [MiniMax M4: 算力约束下的智能前沿](https://www.minimax.io/blog/m4) · [MiniMax-M4 GitHub](https://github.com/MiniMax-AI/MiniMax-M4)（2026-12）
- [MiniMax — Forge V1.0: Scalable Agent RL Framework and Algorithm](https://www.minimax.io/blog/forge-scalable-agent-rl-en-1779896141)
- [站内延伸阅读 — SGLang HiCache 分层缓存与 RDMA 传输解析](/posts/sglang-hicache/)
