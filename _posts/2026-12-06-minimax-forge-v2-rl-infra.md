---
title: "MiniMax Forge V2.0 架构解析：万卡 Agent RL 基础设施"
date: 2026-12-06 20:00:00 +0800
categories: [LLM Infra, RL]
tags: [rl-infra, agentic-rl, minimax, forge, verl, sglang, mooncake, fp4]
description: "拆解 MiniMax M4 背后的万卡 Agent RL 系统 Forge V2.0：前瞻式预测调度、Semi-Async + Fast MegaEngine、双向逐位对齐、Rollout 驱动均衡、零闲置容错与 FP4 RL 数值稳定性，以及对中小规模 veRL 集群的工程启发。"
math: true
toc: true
---

## 太长不看（TL;DR）

2026 年 12 月 4 日，MiniMax 发布了 2.74T 参数、1M 上下文的开源基座模型 MiniMax M4，并公开了支撑其万卡级 Agent RL 训练的系统架构 **Forge V2.0** [1, 2]。

在万卡集群、3T 参数和 1M 上下文规模下，每天并行跑几十组领域专家 RL 与多教师在线蒸馏（MOPD），系统面对的核心矛盾收敛为三件事：**训练稳定性、RL 数值正确性、单卡吞吐效率**。整套 Forge V2.0 架构最值得精读的五个工程判断如下：

1. **RL 调度不能照搬在线 Serving 的被动思维——它是全局可控的封闭负载**。在线推理无法预知外部流量何时到达，只能等队列堆高再响应；但 RL 系统清楚每条轨迹在第几轮、正在调什么工具、攒了多长上下文。Forge 通过 AFlow 全局会话表每 5s 预测未来负载，提前 **5–10s 原地热切换 P/D 角色**，比固定 P/D 配比把有效吞吐提升了 **51%**，比被动响应切换高出 **13%**。
2. **纯混部与纯分离都卡在长尾上，Semi-Async + 低延迟快车道是更优解**。纯混部进训练前必须暂停或排空所有未完成轨迹；纯分离固定死了算力切分比例，且全局 off-policy 漂移难控。Forge 大盘保持训推共卡，仅在训练期留出少量算力跑多 Batch 持久化融合核 **Fast MegaEngine**（单流 >835 tok/s），专门承接阻塞 FIFO 队头或组内最后一条慢轨迹，长尾推理耗时缩短约 **60%**。
3. **训推逐位对齐（Bitwise Alignment）不必以牺牲推理吞吐为代价**。社区普遍习惯在算法侧用 Router Replay 或 Truncated IS 容忍训推误差；Forge 选择在系统侧直接抹平数值漂移，核心原则是**保 Rollout 优先**——MoE 等推理重头模块让 Trainer 反过来调推理侧的 `MegaMoE` 核，RMSNorm 等轻量模块让推理对齐训练核。最终端到端保留 **95.64%** 效率（Rollout 保留 97.25%），把 Bitwise 对齐变成了生产常态。
4. **Rollout 刚跑出的精确元数据，应直接反哺本步 Trainer**。预训练做 MoE 负载均衡只能拿历史步猜未来，但 RL 训练步吃的正是刚刚采样完的这批轨迹。Forge 直接拿 Rollout 逐 Token 专家路由驱动训练侧跨机 Shuffle 与机内零常驻显存临时复制（**Rollout-Driven EPLB**），训练提速 ~**15%**、Decode 提速 **18%**；同时用 **Tree-MSA**（重链优先前缀树）把多轮重分词/改写分叉的训练加速 **1.77×**；用 **Rollout Anchor Replay（RAR）** 只在真实发生拒绝的高熵位置训练投机解码 Draft 模型，稳住了策略漂移下的接受长度。
5. **万卡容错的关键是“状态损失最小 + 恢复资源零闲置”**。推理进程崩溃后，通过本地常驻轻量 `holder` 进程托管 HBM 权重句柄，**约 7 秒原地复活**；异步快照落盘后立刻释放 Host DRAM 反哺给 Rollout 当 L3 KV 池；备机平时跑低优 Rollout 并贡献 DRAM/SSD，坏机时秒级抢占接替，整集群有效无故障时间（ETTR）达到 **>96%**。

### Forge V2.0 核心子系统与实测收益一览

| 子系统模块 | 解决的核心痛点 | 关键机制 | 公开实测数据 [1, 2] |
|---|---|---|---|
| **Predictive Rollout Scheduling** | 迭代初期 Reprefill 洪峰与中段 P/D 配比剧烈波动 | AFlow 全局会话表每 5s 预测工具耗时与输出长度；启动期预留虚拟地址捕获双计算图，5–10s 原地热切换 P/D | Rollout 有效吞吐比固定 P/D **+51%**，比被动切换 **+13%** |
| **Semi-Async + Fast MegaEngine** | 多轮长尾轨迹阻塞 FIFO 窗口队头与训练切换屏障 | 大盘共卡切入训练，仅留少量算力（或 OPD 闲置专家卡）跑融合稀疏注意力/MoE/DSpark 的持久化 Megakernel | 单流 **>835 tok/s**，32 并发 **5,150 tok/s**；长尾耗时 **−60%**，端到端 **1.2×–1.3×** |
| **Checkpoint Service & Delta 热切** | 40+ 领域教师专家在 MOPD 中独占实例算力空转 | 多级内存平面统一权重转换与 RDMA 拉取；利用同源基座专家权重差值稀疏性做 Delta 压缩（仅占 1%–10%） | 3T 规模专家切换耗时 **<10s** |
| **双向 Bitwise 对齐** | 训推前向数值漂移导致梯度偏差与排查成本高 | `split-k=1` + 固定树 AllReduce 保批次不变性；重算子（MoE）训调推，轻量算子（Norm）推调训 | 推理效率 **97.25%**，训练 **87.50%**，端到端 **95.64%** |
| **Tree-MSA & Rollout-Driven EPLB** | 多轮重分词分叉重复计算；3T MoE 专家负载倾斜 | 重链优先前缀树展平 + 按可见面积均衡 CP；Rollout 精确路由驱动训练跨机 Shuffle 与机内临时副本 | Tree-MSA 后段训练 **1.77×**；EPLB 训练 **+15%**，Decode **+18%** |
| **分层容错与可抢占备机池** | 万卡级软硬件故障打断长程沙箱轨迹、热备机闲置 | 每 Iter 异步快照（回退 ≤1 Iter）+ Host DRAM 反哺 L3 KV + HBM `holder` 原地恢复 + 备机平时跑低优采样 | Rollout 原地恢复 **~7s**；集群 **ETTR > 96%**；TPM/chip **7.5M–14.5M** |

---

## 1. 以预测为中心的调度：Predictive Scheduling 与 Semi-Async

多轮 Agent RL 的推理负载在单次迭代内波动极大。迭代刚起步时，权重刚更新、旧 KV Cache 全部失效，所有活跃轨迹瞬间涌入形成一波 **Reprefill 洪峰**；迭代中段，最优 P/D 比例随着工具轮次推进持续漂移；到了迭代末尾，少数需要执行多轮复杂工具调用的慢轨迹拉出长尾，集群并发迅速跌空。

![Forge V2.0 的前瞻式预测调度与 Semi-Async 执行时序](/assets/img/posts/minimax-forge-v2-rl-infra/fig-01-semi-async-timeline.svg)

### 1.1 从“被动响应”到“前瞻预测”

很多 RL 框架直接套用在线推理系统的思路：等 Prefill 队列排长了再触发 P/D 角色切换。但在线服务之所以被动，是因为外部用户的到达时间、输入长度和间隔不可控；**RL Rollout 是一个完全封闭、全局受控的系统**——并发上限是自己设的，每条轨迹在第几轮、正在沙箱里跑什么工具、已经攒了多少上下文，系统一清二楚，且工具返回后立刻进入下一轮推理，不存在不可预测的人工思考停顿。

Forge V2.0 据此把调度改成了前瞻式：
- **状态感知与预测**：外围编排框架 AFlow 维护全局会话表，用 Model-Based 预测器估算每个在途会话的剩余工具耗时与输出 Token 长度，每 **5 秒** 上报给 Forge RL Scheduler。
- **成本建模与原地热切**：Scheduler 结合实时采集的 Prefill/Decode Profile 表和角色切换成本，只要未来窗口内的净吞吐收益超过阈值，就主动触发切换。为了让切换足够便宜，Forge 在启动期就为 P/D 两种角色**预留虚拟地址空间并预先捕获计算图与元数据**，运行时只给活跃角色按需映射物理显存——整个原地 P/D 热切换压缩到了 **5–10 秒**（几乎只剩不可避免的跨并行布局权重通信时间）。

### 1.2 Semi-Async + Fast MegaEngine 治理长尾

前瞻调度解决了常规负载下的 P/D 配比，但解决不了极少数超长慢轨迹。在严格 On-Policy 下，这几条慢轨迹会让末尾大量 GPU 干等；在 Partial Rollout（Windowed-FIFO）下，最慢的一条轨迹会卡死窗口队头，挡住后面已经跑完的整批样本进入训练，同时自身跨多轮迭代累积严重的 off-policy 偏差。

Forge 的解法是把 **Semi-Async** 和 **Fast MegaEngine** 绑定在一起：
- **算力切分**：绝大部分节点保持训推共卡；大盘切入 Trainer 后，只留出极少量算力运行 Fast MegaEngine（在多教师蒸馏 OPD 场景下，直接复用打分闲置的 Expert 节点热切换过来），让未完结的长尾轨迹在训练窗口内继续调工具和解码。
- **按阻塞度提权路由**：每轮开头的 Reprefill 洪峰一过，Scheduler 就结合 AFlow 预测结果与**窗口阻塞程度**筛选快车道对象——比如所在 Prompt Group 只剩最后一条未完成、或者正卡在 FIFO 队头挡住多组已完成样本的轨迹，在并发上限内优先切入 Fast MegaEngine。
- **生产级多 Batch Megakernel**：过去的 Megakernel 多停留在单请求 Benchmark，难以应对并发波动。Fast MegaEngine 为 M4 实现了支持动态多 Batch 的持久化 Megakernel 与静态计算图，融合稀疏注意力、MoE 与 DSpark 投机解码，剥离了小 Batch 下的跨进程调度同步开销。在 DSpark 接受长度为 5 时，单请求速度超过 **835 tok/s**，32 并发总吞吐达到 **5,150 tok/s** [2]，把长尾推理耗时压缩了约 **60%**。

### 1.3 Checkpoint Service 与 MOPD 同源专家 Delta 热切换

在多教师在线蒸馏（MOPD）中，一次实验可能同时挂着 40 多个垂直领域专家模型给学生轨迹打分。各领域流量高度不均，每个专家独占实例会造成大面积空转，必须做时分复用；而如果切一次 3T 模型都要从共享盘重读，上百秒的加载停顿会把算力收益吃光。

Forge 专门抽出一层 **Checkpoint Service**，把多级内存存储（共享盘 / Host DRAM / HBM）与通用权重重分片统一到一个平面：
- 预加载专家权重到分布式内存池，由 Expert Scheduler 按队列深度决定常规切换，并在队头被某几个未打分样本卡住时进入**阻塞抢占模式**优先清空瓶颈专家；
- 更进一步，利用所有领域专家均从同源基座微调、权重差值高度稀疏的特点，做 **Delta-Based Expert Hot-Switching**：提前算好并压缩权重差值（仅占完整权重的 **1%–10%**），切换时经 RDMA 只拉取压缩 Delta 并在加速器上直接解压，将 3T 规模专家切换压到 **10 秒以内**。

---

## 2. 训推协同：双向 Bitwise 对齐与元数据反哺

RL 和独立预训练最大的区别在于，Trainer 消费的就是 Rollout 刚刚产出的轨迹。Forge V2.0 围绕这层强耦合做了四项极具工程借鉴价值的协同优化。

![Forge V2.0 的四条训推协同通道](/assets/img/posts/minimax-forge-v2-rl-infra/fig-02-train-infer-coopt.svg)

### 2.1 以 95.64% 端到端效率实现生产级 Bitwise 对齐

训推前向数值不一致一直是大规模 RL 的顽疾：两侧融合方式、浮点归约顺序、舍入位置不同，叠加推理侧的动态 Batch、Chunked Prefill 和 Prefix Cache 命中差异，极易造成策略梯度噪声。但很多团队不敢上逐位对齐（Bitwise Alignment），担心吞吐掉得太狠。

Forge 把 Bitwise 对齐做成线上常态配置的思路很清晰：
1. **锁死批次不变性**：采用 `split-k=1` 的 GEMM 和固定树形结构的 TP AllReduce，保证单侧输出与 Batch Size、切分方式无关；
2. **按耗时约束双向对齐模块，保 Rollout 优先**：因为 Rollout 占 RL 墙钟时间的大头，在 MoE 这类推理重头模块上，保留推理侧实现，**让 Trainer 反过来调用推理侧的 `MegaMoE` 核**；在 `RMSNorm` 这类推理耗时占比极小的模块上，让推理复刻训练实现，并写自定义融合算子摊薄 Layout 转换开销。

即使同时开启 Fast MegaEngine 和 Tree-MSA，这套对齐方案仍保持了 **Rollout 97.25%、Trainer 87.50%、端到端 95.64%** 的效率比。用不到 4.4% 的端到端开销彻底消除伪数值漂移，让算法团队不再反复怀疑底层精度，这笔账在集群规模上去后非常划算。

### 2.2 用好 Rollout 产出的三份现成元数据

- **Tree-MSA（重链优先前缀树）**：多轮 Agent 一旦发生重分词（Retokenization）或外部 Harness 改写上下文，同一轨迹就会分叉出大量共享长前缀的分支。Forge 把多分支合并成单棵前缀树，按**重链优先（Heavy-Path-First，优先遍历最大子树）**展平为一维序列——既让每个分支的可见祖先聚成少量连续区间、避免树形掩码碎片化，又在超长切分时保住主干不重复拷贝。配合按真实可见面积均衡的 CP 与预编译跨层复用的稀疏掩码，在 AutomationBench 后段拿到了 **1.77×** 的单步训练加速。
- **Rollout-Driven EPLB（路由反哺专家均衡）**：预训练做 MoE 负载均衡只能用历史步猜下一步；而 RL 训练步消费的就是刚采样完的轨迹，Rollout 顺手带回的逐 Token 专家分配就是本步精确的负载分布。训练侧在 Step 开始前按精确计数做跨机 **Expert Shuffle**，层内遇到局部热点再把热点专家流式拷入机内相邻卡的临时缓冲区（用完即释放给下一层复用，**零常驻显存增量**）；推理侧趁每步权重同步顺手重排跨机专家槽位。整套联动换来 **训练 ~+15%、Decode +18%、小 EP Prefill +6%** 的吞吐收益。
- **Rollout Anchor Replay（RAR）与共享 Vision Encoder**：
  - M4 推理用轻量 Draft 模型 DSpark 做投机解码，但随着 RL 策略漂移，冻结的 Draft 接受长度（EAL）会持续下滑；而直接全序列均匀采样的在线联合训练几乎无效。根因在于：**Rollout 总是在主模型的高熵位置拒绝 Draft，而被拒绝的位置恰好就是下一轮 Draft 的起点（Anchor）**——真实 Anchor 高度偏斜在高熵点，均匀采样把监督预算全浪费在了原本接受率已经很高的低熵位置。改为 **RAR（只记录并在真实投机 Anchor 位置采样训练）** 后，Coding RL 的 EAL 全程稳在 **4.4–4.6**。
  - 多模态 RL 冻结 ViT 时，利用 EPD 分离把 Vision Encoder 拆成训推共用节点池：Rollout 算完的 ViT Embedding 写入全局存储池，多轮 Prefill 和 Trainer 直接复用，既省掉训练侧全部视觉重算，又把原图与 ViT 激活清出训练显存，多模态端到端提速 **5%–10%**。

---

## 3. 万卡容错与存储复用：HBM `holder` 与零空转备机池

RL 的容错比预训练更棘手：Trainer 和 Rollout 对故障的容忍特性不同，而且长程 Agent 轨迹已经在外部沙箱里跑了很久，整任务重启代价极高。Forge V2.0 的容错体系沿着“状态损失最小 → 恢复代价最低 → 冗余资源不空转”三条线展开：

![Forge V2.0 的分级故障恢复与多级内存复用架构](/assets/img/posts/minimax-forge-v2-rl-infra/fig-03-storage-fault-tolerance.svg)

1. **每 Iter 异步快照 + Host DRAM 动态反哺 Rollout**：每轮迭代结束后，Trainer 异步将模型与优化器状态持久化成快照（与权重同步、Rollout 并行），故障回退严格不超过 1 Iter。确认落盘完成后，立刻释放 Host 内存里的状态副本，**动态挂载给 Rollout 充当 L3 KV Cache 池**，把训推交接期的主机内存利用率榨干。
2. **HBM 常驻 `holder` 进程（~7 秒原地恢复推理）**：推理引擎进程 OOM 或崩溃后，共享盘里只有旧步权重。Forge 在每次权重同步后，由推理引擎把当前 HBM 权重的物理句柄交给本机常驻的轻量 `holder` 守护进程（仅持引用、零拷贝）。引擎挂掉后原地拉起新进程，直接从 `holder` 拿回句柄，**约 7 秒恢复服务**（含探测全流程 <1 分钟）；期间沙箱连接不断，在途轨迹带着已生成前缀自动切流到健康实例续写。
3. **分级故障处置与可抢占备机池**：硬件监控系统区分偶发软件崩溃（原地重启 Worker）和硬件故障（ECC / RDMA 网卡异常，触发换机）。备机池平时全部作为低优 Rollout 节点干活并贡献 DRAM/SSD 给全局存储池；遇故障或高优任务时秒级退出低优角色，从 Checkpoint Service 的内存平面经 RDMA 拉取最新权重与状态顶替坏机，将集群有效运行时间（ETTR）维持在 **>96%**。

---

## 4. AFlow 网关解耦、MOPD 与 FP4 RL 的数值细节

### 4.1 AFlow：把黑盒 Agent 与环境彻底拆到网关之外

为了同时训练 Claude Code、Codex、OpenCode、MiniMax Code 等黑盒/白盒 Harness，并承接跨应用桌面操作、3D 建模、攻防靶场等百万级沙箱，Forge V2.0 将 Agent 逻辑彻底拆成了独立框架 **AFlow**，与 Forge 之间只通过兼容 OpenAI / Anthropic 协议的薄推理网关对接。

其中最实用的一条细节是 **Sidecar 识别**：黑盒 Harness 运行时除了主对话，内部常会自行发出上下文压缩（Compaction）或旁路总结请求。网关在转发时注入轨迹 ID 与采样预算，自动区分哪些轮次参与策略更新、哪些只做旁路推理，避免训练分布与真实线上运行脱节。

### 4.2 算法与低精度 FP4 RL 踩出的三个关键坑

- **多档位推理开销（Reasoning Effort）防作弊**：只惩罚思考长度会让模型截短单轮思考、改靠疯狂增加工具轮数来补偿，导致轨迹碎片化。在组内低分位数基线上对“思考长度 + 交互轮数”做联合惩罚（且扣分上限低于正负样本奖励差，保排序不翻转），才能在约 80% 输出长度下拿到更高通过率。
- **MOPD 分阶段扩长（Staged Horizon Expansion）防 Context Drift**：合入 192K–512K 长程专家时，从头全长跑在线蒸馏会让前期微小动作偏差在多轮中累积，使后半段掉进专家没见过的分布外状态，尾段偏差反过来污染前半段干净信号。先在 32K 短前缀追平 80%+ 差距（仅用 10%–15% 卡时），再按需扩至 64K/128K 补齐收尾行为，用不到 **40%** 算力即可追平甚至略超专家。
- **FP4 RL 的亚格点更新与优化器噪声陷阱**：
  1. **FP4 权重不翻格**：小学习率 RL 下，FP32 Master Weights 的单步更新小于 NVFP4 半个量化格宽度，冷启动同步到推理侧时 4-bit 码字几乎不动。需加载**高精度 SFT Master Weights** 起训，并在同步 FP4 权重时开启**随机舍入（Stochastic Rounding）**使微小更新在期望上无偏传给 Rollout。
  2. **AdamW 的 $\varepsilon$ 放大未采样词表残差**：On-Policy 策略梯度里每个位置只有采中的 1 个词带直接信号，其余约 20 万个未采样词表行只有极微弱的 Softmax 残差。沿用预训练极小的 $\varepsilon=10^{-15}$ 会把这些微弱残差按自身范数放大成满额步长，长期引发词表/Norm 漂移和复读。把 $\varepsilon$ 调高到残差噪声与有效梯度之间（如 $10^{-7}$）即可干净滤除。
  3. **Muon 动量过冲**：Muon 每步固定正交更新范数，默认 $\beta=0.95$ 在 Semi-Async MOPD 动态分布下惯性过大易过冲；将 $\beta$ 降至 $0.80$ 即可收敛专家与学生的 logprob 差距（$-0.060 \to -0.048$）。

---

## 5. 对我们基于 veRL 的百卡工程实践有哪些直接启发？

虽然万卡 3T 模型和我们目前在 128×H20 集群（`veRL × SGLang × Mooncake`，Qwen3.5-35B 混合架构）上跑的规模不在一个量级，但底层矛盾高度一致。对照我们在 [128 卡异步 RL 项目实践](/ai-infra-interview/projects/#sec-rl) 中已经落地的方案，有四点非常现实、低改造成本的借鉴方向：

1. **共性印证：Semi-Async 与异步存储是必经之路**。我们在 128 卡上已经验证了“Hybrid 混部池两阶段回收（<15s 释放 72GB+ 显存）+ Standalone 常驻池经 Mooncake 零重算接管尾组”（单步 205s → 178s，吞吐 +15.2%，重算 −65%），以及“合并预加载异步 Checkpoint 把主线程停顿从 1018s 压到 1.17s”。这说明中小规模集群上踩出的核心架构演进方向与万卡系统完全同源。
2. **路由升级：从被动 ZMQ 事件响应走向阻塞感知调度**。我们目前的 `ConductorLoadBalancer` 只看当前 `inflight` 和本地块命中分数；下一步可以直接复用 `AgentLoopManager` 掌握的轮次、工具类型和 `TransferQueue` 组齐度，把“Group 最后一条在途轨迹”或“卡在队头的慢轨迹”优先导向低并发副本，进而压低静态 Standalone 常驻池的算力占比。
3. **内存复用与秒级恢复：嫁接 `holder` 与 Host DRAM 反哺**。我们的 `async_checkpoint_batch.py` 已经实现了本地高速盘 Staging 与后台异步写盘，落盘确认后释放的 Host 内存完全可以动态还给 SGLang HiCache L2；同时在单机侧加一个极轻量的 HBM IPC 句柄托管进程，就能把推理 Worker 崩溃后的恢复耗时压到十秒级。
4. **MoE 协同与低精度避坑**：在 35B/更大规模 MoE 模型上，Rollout 顺手带回逐层专家命中计数指导 Trainer 均衡，以及在开启低精度 RL 时重点核查 Stochastic Rounding 与 AdamW $\varepsilon$ 设置，都是几乎没有架构侵入性、但收益极高的工程动作。

---

## 参考资料

1. [MiniMax — Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)（2026-12-04）
2. [知乎 — MiniMax Forge 钟鱼关于 M4 RL Infra 与算法的技术解析](https://www.zhihu.com/question/2112081389369806955/answer/2112273328207564961)（2026-12）
3. [MiniMax-M4 Repository & Technical Report](https://github.com/MiniMax-AI/MiniMax-M4)（2026-12）
4. [MiniMax — Forge V1.0: Scalable Agent RL Framework and Algorithm](https://www.minimax.io/blog/forge-scalable-agent-rl-framework-and-algorithm)
5. [延伸阅读 — 128 卡 veRL × SGLang × Mooncake 异步 RL 架构与源码笔记](/ai-infra-interview/projects/#sec-rl)
