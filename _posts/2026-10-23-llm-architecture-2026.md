---
layout: post
title: "前沿大模型架构解析：Linear 与 Sparse Attention"
date: 2026-10-23 12:00:00 +0800
categories: [LLM Infra, Architecture]
tags: [llm, attention, gdn, mla, moe, kv-cache, qwen, glm, deepseek]
description: "从 128K 长上下文推理瓶颈出发，按第一性原理拆解 Linear Attention（GDN / KDA）与 Sparse Attention（MLA / DSA / QSA / CSA2 / CED），结合 Qwen3.8、GLM-5.3 与 DeepSeek-V4.1 做同标尺显存对比与多类型缓存管理分析。"
math: true
toc: true
---

## 太长不看（TL;DR）

近两年大模型论文涌现了大量新模块缩写，但站在推理系统视角，**长上下文 Attention 的演进归结为两条主线：把历史压成固定状态矩阵（Linear Attention），或者保留逐 Token 缓存但压小体积并稀疏读取（Sparse Attention），以及两者的按层混用**。

1. **主线一（Linear Attention）把变长历史压进固定大小的状态矩阵。** 单请求状态体积与上下文长度无关，但远距离精确复制偏弱，通常按 3:1 混入全注意力或稀疏注意力层，且短请求高并发时固定状态池（`State Pool`）往往比 `KV Pool` 先满。
2. **主线二（Sparse Attention + KV 压缩）保留逐 Token 寻址，靠低秩投影、量化、块级稀疏筛选和跨层共享把存储与访存降下来。** 主注意力读取的 Token 变少了，但多出轻量索引扫描、Top-K 排序和非连续访存的融合算子开销，核心靠块级聚簇与跨层复用压低索引成本。
3. **纯注意力路线已经能通过“分层生产 + 跨层共享 + 短窗口重放”把持久缓存压到百 MiB 级。** 以 DeepSeek-V4.1-Flash 为例，前 20 层因果编码器统一投影后 20 层所需的全局 KV，再叠加跨层复用和 FP4 量化，128K 上下文持久化 Global KV 仅约 111 MiB，同时 Prefill 阶段只需激活前一半网络。
4. **推理引擎不能再只管理单一的 `Paged KV Pool`。** 新一代模型的一条请求同时携带压缩 KV 页、循环状态矩阵、短卷积窗口、稀疏索引和局部滑动窗口，必须按体积、可切片性与重算代价分层驻留、落盘或按需重放。

### Linear 与 Sparse 路线对比

| 对比维度 | 主线一：Linear / Recurrent（GDN / KDA） | 主线二：Sparse + 压缩 KV（MLA + DSA / QSA / CSA2） | 混合架构折中（Qwen3.8 / GLM-5.3-Flash） |
|---|---|---|---|
| **核心机制** | 用门控 Delta Rule 动态更新固定维度状态矩阵 $S_t$，不保留逐 Token K/V | 保留逐 Token（或块）的压缩 Latent KV，查询前由 Indexer 筛选 Top-$K$ | 3 层 Linear 吸收局部与中程上下文 + 1 层全局/稀疏 Attention 负责精确检索 |
| **单请求状态随长度 $L$ 的增长** | **$O(1)$ 恒定**（仅取决于层数与 Head 维度，与 $L$ 无关） | **$O(L)$ 线性增长**（通过 MLA 低秩投影 + FP4/FP8 + 跨层共享压低系数） | 固定大小的状态（`State Pool`）+ 少量 Attention 层 KV 的线性增长 |
| **Decode 每步访存复杂度** | **$O(1)$**，仅读写当前层的固定矩阵 $S_t$ | **$O(K)$**（主注意力仅读选中的 $K$ 个位置，Indexer 扫描轻量索引） | 75% 的层执行 $O(1)$ 矩阵更新，25% 的层执行 $O(L)$ 或 $O(K)$ 检索 |
| **短请求高并发 vs 超长上下文** | 长序列省显存；短序列高并发下固定状态开销占比高 | 短序列开销极小；超长序列受限于总 KV 容量与 Indexer 扫描耗时 | 需拆分为 `KV Pool` + `State Pool` 独立管理，防止短请求占满 `State Pool` |
| **Prefix Cache 与 PD 分离迁移** | 状态依赖完整前缀，只能在 Checkpoint 边界恢复，差值部分需 Replay | 按 Token Page 哈希寻址，任意页边界可拼接、可按层流水线搬运 | 跨节点迁移需同时对齐 KV 页表、最近一次 State Checkpoint 与尾部增量重放 |
| **主要代价与局限** | 远距离精确复制与多键值冲突下易发生状态覆写 | Indexer 漏召回会影响检索精度；非连续 Gather 依赖块级聚簇与定制 Kernel | 依赖 1:3 穿插的 Attention 层保障精确检索，训练需配合门控与蒸馏稳定 |

---

## 1. 长上下文推理的物理瓶颈与演进路线

设想一个正在跑多轮工具调用的 Research Agent：历史上下文已经攒到 **128K Token**，本轮工具刚返回 2K Token 的检索结果，模型需要接着生成 800 Token。在 P/D 分离的推理集群里，这条请求要走完四步：**恢复可复用的历史状态 → Prefill 新增 2K Token → Decode 800 个输出 Token → 提交本轮新增状态**。

对于传统 MHA / GQA Transformer，128K 上下文会在四个环节同时撞墙：
1. **Prefill 计算量**：前缀缓存未命中时，128K Token 必须重新走完所有层的 Attention，二次方复杂度直接推高首字延迟（TTFT）。
2. **Decode 访存带宽**：每生成一个输出 Token，每一层都要从 HBM 读取前序 128K 个位置的 K/V，单步延迟完全卡在显存带宽上。
3. **显存与内存驻留容量**：大量等待工具返回或人工审批的并发 Agent 会长期占着 HBM 和 Host DRAM。
4. **跨节点传输体积**：P/D 分离时，Prefill 节点需要通过 RDMA 把生成的状态搬到 Decode 节点。

把一层 Transformer 拆开看，近两年的架构改动分别落在互不冲突的三个位置：**Token Mixer**（序列维如何读取历史，决定缓存形态）、**Channel Mixer**（MoE 稀疏激活，决定每步权重访存与跨卡通信）以及**残差连接与外部词组表**（如 mHC 残差稳定深层训练，Engram / N-gram 把高频词组拆成跨请求共享的只读 Host 查找表）。本文聚焦直接决定长上下文缓存与访存的 Token Mixer，围绕上述瓶颈，主线演进可以归纳为四类减法：

![图 1｜大模型历史状态处理路线总览](/assets/img/posts/llm-architecture-2026/fig17-architecture-roadmap.svg)

- **压缩单 Token 的 KV 维度（GQA → MLA → FP4）**：保留逐 Token 寻址，把单个 Token 的缓存字节数压低 80%–95%。
- **改用固定循环状态（Linear Attention → DeltaNet → GDN / KDA）**：取消逐 Token KV 表，把变长历史压进固定大小的二维矩阵。
- **裁剪单次注意力读取的位置（DSA / QSA / CSA2）**：保留完整或压缩的 KV，主 Attention 前先用轻量 Indexer 挑出 Top-$K$ 位置，跳过其余 HBM 读取。
- **跨层共享 KV 与索引（IndexShare / CED / CSA2 Reuse）**：由特定层集中生成 Global KV 与 Top-$K$ 索引，后续层直接复用，减少重复计算与存储层数。

---

## 2. 逐 Token KV 压缩：从 MHA / GQA 到 MLA

在保留逐 Token 寻址的前提下，降低 KV Cache 体积的第一步是压小每个 Token 保存的元素数。标准 MHA / GQA 的逻辑 KV 容量为：

$$B_{KV}=L\cdot N_{\mathrm{layers}}\cdot 2\cdot H_{KV}\cdot d_h\cdot b.$$

以 32 层、8 个 KV Head、Head Dim 128、BF16（2 Bytes）为例，单 Token 的逻辑 KV 为 `128 KiB`，128K 上下文占 **16 GiB**（FP8 下为 8 GiB）。Qwen3.8 的 23 个全注意力层采用 16:1 GQA（64 个 Q Head 共享 4 个 KV Head，Head Dim 256），把单层单 Token 的 FP8 KV 降到了 `4 × 256 × 2 × 1 B = 2 KiB`。

![图 2｜MHA / GQA / MLA 的历史缓存布局](/assets/img/posts/llm-architecture-2026/fig03-kv-mla.svg)

DeepSeek-V2/V3 提出的 **MLA（Multi-head Latent Attention）** 则把所有 Head 的 K 和 V 联合投影到一个低维潜在向量 $c_t^{KV}$：

$$c_t^{KV}=W_{DKV}h_t,\qquad K_t=W_{UK}c_t^{KV},\quad V_t=W_{UV}c_t^{KV}.$$

缓存池中每个 Token 每层只需保存 512 维的 $c_t^{KV}$ 和 64 维的解耦 RoPE 位置向量（共 576 个元素）。推理执行时，MLA 依赖 **Weight Absorption（权重吸收）** 避免把全尺寸 K/V 展开回显存：

$$q_t^\top (W_{UK}c_j^{KV})=(W_{UK}^\top q_t)^\top c_j^{KV}.$$

利用矩阵乘法结合律，把上投影矩阵 $W_{UK}^\top$ 提前吸收到当前步的 $q_t$ 上，历史缓存读出来后直接与变换后的 Query 做内积。正如 [SGLang HiCache 解析](/posts/sglang-hicache/#ch10) 所拆解的，由于 $c_t^{KV}$ 在按 Head 切分前就已经算出，所有 TP Rank 上的 Latent KV 完全一致，跨机备份时仅需 Rank 0 写一份。

---

## 3. 主线一：Linear Attention（GDN 与 KDA）

即便用了 MLA，只要还保留逐 Token KV，缓存容量仍随序列长度 $L$ 线性增长。面向百万 Token 级上下文，第一条主线是**不再保存逐 Token KV 表，改用固定维度的循环状态矩阵 $S_t$**。

### 3.1 从朴素 Linear Attention 到 GDN 与 KDA

基础 Linear Attention 去掉了 Softmax，直接把历史 $k_t v_t^\top$ 的外积累加进形状为 $d_k \times d_v$ 的状态矩阵 $S_t$：

$$S_t\in\mathbb{R}^{d_k\times d_v},\qquad S_t=S_{t-1}+k_tv_t^\top,\qquad y_t=S_t^\top q_t.$$

早期 Linear Attention 表达能力受限的根因很直接：**这个公式只有累加，没有定向擦除**。序列一长，相似 Key 对应的不同历史 Value 会不断叠在同一块矩阵空间里，旧的键值关联擦不掉，检索很快串味。

**DeltaNet** 用 Delta Rule（误差修正更新）补上了“定向覆盖”：写入新信息前，先用旧状态预测当前 Key 对应的旧值 $S_{t-1}^\top k_t$，算出与目标 $v_t$ 的残差 $e_t$，再按残差修正矩阵。在此基础上，**GDN（Gated DeltaNet）** 加入了遗忘衰减门 $\alpha_t \in (0, 1)$，允许在话题切换时整体衰减旧状态：

$$\begin{aligned}
\widetilde S_{t-1}&=\alpha_t S_{t-1} \quad &&\text{（1. 按衰减门 }\alpha_t\text{ 缩放旧状态）}\\
e_t&=v_t-\widetilde S_{t-1}^{\top}k_t \quad &&\text{（2. 读取当前 Key 的旧预测值并计算残差）}\\
S_t&=\widetilde S_{t-1}+\beta_t k_t e_t^{\top} \quad &&\text{（3. 按写入强度 }\beta_t\text{ 修正状态矩阵）}\\
y_t&=S_t^{\top}q_t \quad &&\text{（4. 用当前 Query 读取输出）}
\end{aligned}$$

![图 3｜GDN 的 Read → Delta Update → Output 数据流](/assets/img/posts/llm-architecture-2026/fig04-gdn-flow.svg)

GLM-5.3-Flash 采用的 **KDA（Kimi Delta Attention）** 与 GDN 同属门控 Delta 更新家族，核心差异在衰减门的粒度：GDN 的 $\alpha_t$ 是 **Head 级标量**，同一 Head 内整个状态矩阵按同一比例衰减；KDA 把标量门细化为 **通道级对角衰减门 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$**（即 $\widetilde S_{t-1} = \operatorname{Diag}(\boldsymbol{\alpha}_t)\, S_{t-1}$），让不同特征维度可以各自保留长程记忆或快速遗忘局部信息，同时依然兼容分块并行硬件加速。

算子实现上，Prefill 与 Decode 走的是两条路：Decode 阶段按单 Token 串行更新 $S_t$；Prefill 阶段如果逐 Token 启动 CUDA Kernel 会被 launch 延迟拖垮，必须使用 **Chunkwise Parallel（分块并行融合算子，如 FLA / FlashQLA）**，在 64 或 128 Token 的块内转为矩阵乘法并行计算，仅在块边界串行传递状态 $S$。

### 3.2 短请求高并发下的 GDN 显存占用

实际模型里，每层 GDN 要保存两部分请求状态：循环矩阵 `SSM State`（即 $S_t$）和短因果卷积滑动窗口 `Conv State`（保存最近 `kernel_size - 1` 个 Token 的输入）。

![图 4｜GDN State 的张量排布：Recurrent Matrix + Conv Ring](/assets/img/posts/llm-architecture-2026/fig05-gdn-layout.svg)

按 **Qwen3.8-2.4T-A95B** 在 vLLM 中的公开部署配置（BF16 State）逐项算一遍 [1, 3]：
- **单层 `SSM State`**：`128 value heads × 128 value dim × 128 key dim × 2 Bytes = 4 MiB`；
- **单层 `Conv State`**：`(2 × 16 × 128 + 128 × 128) × (4 - 1) × 2 Bytes = 120 KiB`；
- **69 层 GDN 合计**：每条请求固定占用 **$69 \times 4.117\,\text{MiB} \approx 284\,\text{MiB}$**。

同模型中 23 层 Full Attention（FP8 KV）每层每 Token 占 `2 KiB`，23 层合计**每 1K Token 占 46 MiB**。单个请求的总状态容量为：

$$B_{\text{Qwen3.8}}(L) = \underbrace{284\,\text{MiB}}_{\text{69 层 GDN 固定状态}} + \underbrace{46\,\text{MiB} \times \frac{L}{1024}}_{\text{23 层 Full Attention 线性增量}}.$$

这组定量关系带来一个很反直觉的部署结论：
- 当上下文 $L = 128\text{K}$ 时，284 MiB 的 GDN 状态仅相当于约 6K Token 的 Full Attention KV，总状态约 **6.03 GiB**；
- **当负载是 $L = 512$ 的短请求高并发时**，23 层 Full Attention 仅占 23 MiB，而 69 层 GDN 仍要固定占掉 284 MiB（总计 **307 MiB/请求**，比传统 32 层 GQA FP8 的 32 MiB 高出近 10 倍）。因此在 SGLang 和 vLLM 部署 Qwen3.8 或 GLM-5.3-Flash 时，如果只盯 KV Token Pool，往往 KV 池还很空，系统并发上限（`max_running_requests`）已经先被 `GDN / KDA State Pool` 限住了。

### 3.3 Prefix Caching 与投机解码的适配难点

传统 KV Cache 每个 Token 位置相互独立，RadixAttention 可以按 16-Token Page 任意切分和复用前缀。GDN / KDA 的状态矩阵 $S_t$ 则是整段前缀递推的结果：
- **无法在任意 Token 位置切片恢复**：如果缓存池只在第 8192 Token 处存了 State 快照，新请求命中了前 10000 Token 的文本前缀，系统无法直接截出 $S_{10000}$，必须先加载 $S_{8192}$，再把第 $8193 \sim 10000$ 这 1808 个 Token 跑一遍增量重放（Replay）。
- **投机解码（Speculative Decoding）状态回滚**：传统 KV Cache 在草稿 Token 被拒绝时回退有效长度指针就行；GDN 的状态矩阵已被原地改写，回滚要么在验证前备份整块 284 MiB 状态，要么只能在确认接受的 Token 边界再提交状态。

---

## 4. 主线二：Sparse Attention（DSA、QSA、CSA2）

第二条主线保留逐 Token（或块级）的 KV 存储，但在主 Attention 计算之前插入一个轻量 Indexer，只把相关性最高的 Top-$K$ 个历史位置拉进来算：

$$\mathcal I_t=\operatorname{TopK}\!\left(\operatorname{Indexer}(q_t,K_{\mathrm{index}})\right),\qquad
o_t=\operatorname{Attention}\!\left(q_t,K[\mathcal I_t],V[\mathcal I_t]\right).$$

![图 5｜Sparse Attention：轻量 Indexer、筛选与 Core Attention](/assets/img/posts/llm-architecture-2026/fig06-sparse.svg)

### 4.1 主 Attention 之外的索引与访存开销

如果 1M 上下文里只选 Top-512 算主 Attention，主注意力的计算和 KV 读取量确实降了三个数量级。但在真实 GPU 上，Sparse Attention 的端到端耗时要同时算三笔账：**Indexer 打分扫描 + Top-K 排序 + 主 Attention 的非连续内存 Gather**。

在 1M 上下文下，索引扫描本身就可能成为新瓶颈：假设单层 Indexer Key 维度为 128、用 BF16 逐 Token 存储，每步 Decode 仅扫描单层 Indexer 就要从 HBM 读 **256 MiB**，把主 Attention 省下来的带宽又吃回去了。另外，如果选出的 Top-512 位置在显存里零散分布，主 Attention 做逐 Token 散点 Gather 时，每次只能搬几个字节，根本喂不饱 GPU Tensor Core 所需的连续矩阵乘瓦片（Tile）。

### 4.2 降低索引与访存开销的工程做法

主流模型围绕上面三个瓶颈，从三个层面压低索引和访存成本：

1. **低精度轻量 Indexer（DeepSeek DSA / CSA2）**：主 Attention 读 512 维的 MLA Latent，而 Indexer 使用维度更小、精度压到 FP4（带分组 Scale）的独立索引向量，把每个历史位置的索引字节数砍到一个极小的量级。
2. **按块池化与块级聚簇（Qwen QSA / GLM IndexPool / DeepSeek 8-Token 块）**：把相邻 $r$ 个 Token 划成一个 Micro-block（如 4 或 8 个 Token），先聚合为一个块级 Key 再参与打分。以前面 1M 上下文、128 维 Indexer 为例，叠加 **8-Token 块池化 + FP4** 后，单层扫描量直接从 256 MiB 降到 **8 MiB**（压缩 32 倍）。
   - Qwen3.8-Flash-Next 的 **QSA** 先做 AvgPool 和 RMSNorm 聚合块级 Key（池化后再加 RoPE 位置编码，避免块内不同旋转相位的向量互相抵消）[2]；
   - GLM-5.3-Flash 的 **IndexPool** 把 4 个历史 Indexer Key 压成 1 个，把索引扫描长度降到 1/4 [5]；
   - 块级筛选还有一个直接的硬件收益：主 Attention 读入的是连续的 8-Token 或块级 KV 片段，比逐 Token 散点 Gather 更容易凑齐 Tensor Core 的矩阵乘形状（如 `FlashMLA` 定制核）。

$$\hat k_b=\mathrm{RMSNorm}\!\left(\operatorname{AvgPool}(k_{br:\,(b+1)r})\right).$$

3. **跨层共享索引与 KV（GLM IndexShare / DeepSeek CSA2）**：相邻深度的 Transformer 层关注的长程历史区域高度重合。GLM-5.3 的 **IndexShare** 让相邻多层共享同一组 Top-$K$ 选中下标，只在某些层跑 Indexer [4]；DeepSeek-V4.1 的 **CSA2** 更进一步，连底层存储的 Main KV 和 Indexer K 都跨层共享（第 5.3 节展开）。

### 4.3 Prefill 与 Decode 的不对称性与召回风险

- **Decode 受益远大于 Prefill**：Decode 阶段单步只有 1 个（或投机解码的几个）Query，完全受限于 HBM 带宽，稀疏裁剪能直接换来吞吐翻倍；Prefill 阶段所有历史 Token 都要先算出 Indexer K 写入缓存，而且长块之间本就能靠 FlashAttention 高效做矩阵乘，稀疏收益受制于索引构建和筛选开销。
- **漏召回风险与局部兜底**：Indexer 的权重和精度比主 Attention 轻得多，一旦在百万 Token 里漏召回了关键的代码定义或哈希值，主 Attention 根本看不到它。因此稀疏注意力层几乎都要配一个**局部滑动窗口（SWA）**兜底最近邻上下文，保证局部 100% 连续可见，再由稀疏通路负责远距离召回。

---

## 5. 三家代表架构拆解：Qwen3.8、GLM-5.3 与 DeepSeek-V4.1

看清 Linear 与 Sparse 两条主线后，2026 年三家代表架构的设计选择就非常清楚了：Qwen3.8 走「Linear + Full 混合」，GLM-5.3-Flash 走「Linear + Sparse 双混合」，DeepSeek-V4.1-Flash 则把「纯 Attention 压缩」推到了极致。

### 5.1 Qwen3.8 系列：3:1 GDN 混合与 Host 查表

**Qwen3.8-2.4T-A95B** 共 92 层，按 `23 × [3 × GDN + 1 × Gated Full Attention]` 周期排列（69 层 GDN + 23 层全注意力，每层后接 512 专家 Top-10 + 1 Shared 的 MoE）[1]。

![图 6｜Qwen3.8：92 层、23 组 3:1 Hybrid Attention](/assets/img/posts/llm-architecture-2026/fig08-qwen.svg)

固定维度的状态矩阵 $S_t$ 属于有损压缩，擅长连续语境和局部依赖，但在长距离精确复制（如跨数万 Token 提取特定哈希值或变量名）上存在精度损失。每 3 层 GDN 后插 1 层 Gated Full Attention，用 75% 的层砍掉长序列 KV 增长，同时靠 25% 的全注意力层保住逐 Token 精确检索。

研究原型 **Qwen3.8-Flash-Next** [2] 在 3:1 骨架上继续做了三处探索：把部分全注意力层换成微块稀疏注意力 **QSA**；引入**四分支 Gated Residual（门控残差）**稳定深层混合网络训练；以及从主干 FFN 里剥离出 **51B 参数的 N-gram Embedding 表**。由于查表索引只依赖输入 Token 的字面 N-gram，这张 51B 静态表可以直接常驻 **Host CPU 内存**，分词后经 PCIe 异步预取所需行，完全不占 GPU HBM。

### 5.2 GLM-5.3 系列：KDA 与 Sparse MLA 的双重混合

GLM-5.3 系列分出两条线 [4, 5]：
- **GLM-5.3（744B-A40B，78 层）** 走纯稀疏注意力路线，采用 **MLA + DSA + IndexShare**；
- **GLM-5.3-Flash（320B-A18B，45 层文本 + 24 层视觉）** 把 Linear 和 Sparse 两条路线合在一起：前 44 层按 `11 × [3 × KDA + 1 × Sparse MLA]` 交替，第 45 层为 KDA，并在 Sparse MLA 层用 **IndexPool（4 合 1）** 压低索引扫描长度。

![图 7｜GLM-5.3-Flash：34 层 KDA + 11 层 Sparse MLA 与双缓存池](/assets/img/posts/llm-architecture-2026/fig10-glm.svg)

相比 Qwen3.8 的 `GDN + Full GQA`，GLM-5.3-Flash 的取舍很鲜明：不仅用 34 层 KDA（通道级细粒度衰减门）取代 3/4 层的 KV，还把剩下的 11 层全局注意力从 Full GQA 换成了 **Sparse MLA**，进一步把随长度增长的线性项压低。

部署代价落在运行时管理上：SGLang 部署 GLM-5.3-Flash 时必须拆出 **`Paged KV Pool`**（服务 11 层 Sparse MLA）和 **`KDA State Pool`**（服务 34 层 KDA）[5]，配合 **ReplaySSM** 做前缀增量重放，并用 **EPD（Encode–Prefill–Decode 分离）** 把 24 层 Vision Encoder 的显存峰值与文本 Decode 隔离开。

### 5.3 DeepSeek-V4.1-Flash：完整走一遍 CED、CSA2 与 Bounded Replay

**DeepSeek-V4.1-Flash（总参数 552B）** 不引入任何 Linear / RNN 状态，完全留在注意力体系内，但把 128K 上下文的持久化 Global KV 压到了 **约 111 MiB** [6, 7]。要真正看懂它，最好的方式是**拿前面那条 128K Agent 请求，从第 1 层到第 40 层完整走一遍 Prefill 和 Decode**。

#### 1）CED（Causal Encoder-Decoder）：Prefill 8B 与 Decode 16B 的由来

V4.1-Flash 的 40 层主干分成 **前 20 层 Causal Encoder** 和 **后 20 层 Decoder**。这里先澄清一个最容易误解的词：它虽然叫 Encoder，但带了 **Causal（单向因果掩码）**，并不是 T5 那种双向编码器。原因很简单：如果前 20 层是双向可见的，多轮 Agent 追加一段新工具输出时，前面 128K 历史特征全得重算，前缀缓存就废了。

两边各自负责什么？
- **前 20 层 Causal Encoder**：对全部输入 Token 做标准因果前向（含全局注意力与局部 SWA），产出第 20 层隐状态 $H_{20}$；
- **后 20 层 Decoder**：每层只自己算局部滑动窗口注意力（SWA，窗口 128 Token），而它需要的长程 **Global KV（$C_l$）和稀疏索引向量（$Z_l$）统一由 $H_{20}$ 线性投影生成**，不依赖 Decoder 前序层的隐状态：

$$C_l=H_{20}W^{KV}_l,\qquad Z_l=H_{20}W^Z_l,\qquad (l>20).$$

![图 8｜DeepSeek-V4.1 CED：20 层 Causal Encoder 与 20 层 Decoder](/assets/img/posts/llm-architecture-2026/fig11-ced.svg)

顺着这条数据流，**Prefill 8B vs Decode 16B** 的谜底立刻就解开了：
- **做 128K Prefill 时**：前面绝大部分历史 Token（前 127K+）**只需跑完前 20 层 Causal Encoder**，算出 $H_{20}$ 并投影出上层 Global KV 就结束了，完全不用进后 20 层 Decoder（这些历史 Token 在 Decoder 侧既不产出新 Global KV，也不会落在后续生成的 128 窗口里）；只有序列末尾靠近生成位置的最后 128–140 个 Token，才会继续过完后 20 层 Decoder 把局部 SWA 状态填满。因此长上下文 Prefill 平均每 Token 只激活前一半网络（约 **8B** 参数）[6]。
- **做 Decode 生成新 Token 时**：每吐出 1 个新 Token 都要完整走完全部 40 层（前 20 层 Encoder 约 8B + 后 20 层 Decoder 约 8B = **16B**），才能得到最终词表 Logits。

这种“Prefill 轻、Decode 重”的非对称激活比，刚好踩在长工具输入、相对短输出的 Agent 负载甜点上。

#### 2）CED 与 CSA2 的分工：KV 来源与跨层复用

理解了 CED 之后，再看后 20 层 Decoder 内部的 **CSA2（Compressed Sparse Attention 2）** 就不会前后打架了，两者分工很清楚：
- **CED 解决的是“Global KV 的输入来源”**：统一由 $H_{20}$ 投影，因此 Prefill 不必逐层跑 Decoder；
- **CSA2 解决的是“后 20 层里到底要存几份 Global KV、跑几次稀疏筛选”**：后 20 层不会每层都独立投影并保存一份 Global KV，它们按角色分为三类，共享同一份投影结果与索引：

![图 9｜CSA2：Full / Reindex / Reuse 跨层共享](/assets/img/posts/llm-architecture-2026/fig12-csa2.svg)

- **Full 层**（例如 Decoder 首层）：真正用投影矩阵从 $H_{20}$ 生成并保存这一组的 **Main KV** 与 **Indexer K**，然后用**两级层次化稀疏索引（Hierarchical Sparse Indexer）**筛选历史位置。因为 1M 上下文逐 Token 扫太慢，先按 8-Token 块粗筛出 2,048 个块（共 16,384 个候选位置），再在这 16K 候选池里精筛出本层需要的 **Top-512**；
- **Reindex 层**：**不单独保存 Global KV 和 Indexer K**，直接复用前序 Full 层存下的那份，只用本层 Query 在这 16,384 个候选池里重新挑出本层的 Top-512；
- **Reuse 层**：连 Top-512 下标都直接复用前序层，本层零索引开销，直接算主注意力。

另外，**每一层 Decoder 内部都是双路互补的**：远距离靠 Sparse Global Attention 从历史里召回 Top-512，最近 128 个 Token 则靠每层独立的局部 **SWA** 100% 连续精确覆盖，兜住稀疏索引可能漏掉的近邻上下文。

#### 3）890 Bytes / Token 的压缩拆解与 Bounded Replay

传统 40 层 MLA 如果每层都按 FP8 存 576 维，单 Token 要超过 23 KiB。DeepSeek-V4.1-Flash 把持久化 Global KV 压到 **约 890 Bytes / Token（128K 约 111 MiB，前代 V4-Flash 的 1/4）**[6]，靠的是三层乘法叠加：
1. **层数缩减**：CED + CSA2 跨层共享后，真正需要持久化存储 Global KV 的只有极少数生产层，而不是全部 40 层；
2. **FP4 量化**：对需要长期驻留的 Global Main KV 做量化感知训练并压到 **FP4（E2M1 + 分组 Scale）**（以 DeepInfer 仓库口径，压缩后主 KV 每 Token 仅 288 字节，再叠加低维 FP4 Indexer K），而对误差更敏感的局部 SWA KV 保持 FP8；
3. **局部 SWA 不进持久盘，Miss 时靠 Bounded Replay 重建**：每条序列的前 20 层 SWA 仅占约 **1.35 MiB**（`20 层 × 134 Token × 528 B`，常数大小），只在 Host DRAM 短期驻留、不写入远端 SSD / 3FS；后 20 层 Decoder 的 SWA 甚至连 Host 都不存。

![图 10｜Global KV 长驻、SWA 短驻与 Bounded Replay](/assets/img/posts/llm-architecture-2026/fig13-replay.svg)

这里最关键的是 **Bounded（有界）** 两个字：当一条 128K 历史请求回来，持久池里的 Global KV 命中了，但短期驻留的 SWA 已经过期淘汰怎么办？因为全量 Global KV 都在，系统**完全不需要重算前面的 128K 历史**，只需拿序列末尾固定窗口 `n_win`（如 128 个）Token，配合已缓存的 Global KV 做一次局部前向重放，就能重建 SWA 状态。**无论上下文是 10K 还是 1M，SWA 重建代价都是常数级的**。只持久化 Global KV + 按需重放 SWA 后，V4.1 的持久化缓存总占用降到了前代 V4 的 **1/8**。

除了 Attention 缓存体系，V4.1-Flash 还配了两项配套结构：**Engram 条件记忆表（196B 参数）**，把高频静态词组抽成按词表分片的大 FP8 查表（占总参数 1/3 以上，常驻 Host 内存走单边 RDMA 预取，不增加矩阵乘 FLOPs）；以及 **DSpark 投机解码**，按草稿置信度动态分配每步验证预算。想看这套结构在推理引擎里的真实代码布局（`StateBlock`、YOCO 截断、128-Token 分页和 `L − 134` 命中上界），可以直接延伸阅读 [DeepSeek DeepInfer 与国产算力适配](/posts/deepinfer-ascend/)。

### 5.4 MoE 访存瓶颈与闭源参照（gpt-oss-120b）

以上三家模型在 Channel Mixer 侧全部采用大专家数稀疏 MoE（Qwen3.8 512 专家 Top-10，GLM-5.3-Flash 288 专家 Top-8，DeepSeek-V4.1 同样走宽专家并行）。在 EP（Expert Parallelism）部署下，每 Token 激活参数量（如 18B 或 95B）并不能直接线性换算成 Decode 延迟：一旦并发 Batch 增大到数十个 Token，被选中的专家并集很快覆盖大部分路由专家，GPU 仍需从 HBM 读接近全量的专家权重；同时热点专家造成的负载倾斜会让其余卡在 `All-to-All Combine` 屏障前空等。

闭源模型方面，GPT-6 与 Claude 5.5 未公开内部层排布，但 OpenAI 开源的 **`gpt-oss-120b`**（36 层，116.8B 总参数 / 5.1B 激活参数，128 Experts Top-4，Full GQA 与 128 窗口 Local Attention 交替，MXFP4 量化）[8] 提供了一个干净的公开参照基线。

---

## 6. 同标尺横向对比：从 512 短并发到 128K 长上下文

看完三家模型的具体机制后，把它们放回同一张全景图与同一个定量标尺下对比，各条路线的甜点区一目了然。

![图 11｜主流模型架构路线与历史状态全景](/assets/img/posts/llm-architecture-2026/fig18-model-landscape.svg)

### 主流模型架构总览

| 模型 | 总参数 / 激活参数 | Token Mixer 层级排布 | 每请求历史状态形态 | MoE 与辅助结构 | 推理系统关注点 |
|---|---|---|---|---|---|
| **Qwen3.8-2.4T-A95B** | 2.4T / 95B | 92 层：`23 × [3 GDN + 1 Gated Full Attn]` | 69 层 GDN State（固定 **284 MiB**）+ 23 层 GQA KV（**46 MiB / 1K**，FP8） | 512 Experts（Top-10 + 1 Shared），MTP | 短请求高并发先打满 `State Pool` |
| **Qwen3.8-Flash-Next** | 研究原型 | GDN + **QSA（微块稀疏注意力）** | GDN State + Micro-block 稀疏 KV | 四路 Gated Residual + **51B Host N-gram 表** | 块级 AvgPool 降索引扫描；CPU 异步查表 |
| **GLM-5.3-Flash** | 320B / 18B | 45 层：`11 × [3 KDA + 1 Sparse MLA] + 1 KDA` | 34 层 KDA State + 11 层 Sparse MLA KV + **IndexPool（4 合 1）** | 288 Experts（Top-8 + 1 Shared），mHC | 同时维护 `KV Pool` + `KDA State Pool`，配 ReplaySSM |
| **DeepSeek-V4.1-Flash** | 552B / Prefill 8B, Decode 16B | 40 层：**20 Causal Encoder + 20 Decoder（CED + CSA2）** | **FP4 Global KV（~890 B/Token）** + Host 短驻 SWA（~1.35 MiB） | Engram（196B）+ Single-Pass mHC + DSpark | 上半段 Decoder 免长前缀 Prefill；SWA 按需 Bounded Replay |
| **gpt-oss-120b** | 116.8B / 5.1B | 36 层：Full GQA 与 Local Window（128）交替 | 标准 GQA KV Pages + 128 窗口局部 KV | 128 Experts（Top-4），MXFP4 | 全注意力 + 滑窗 + MoE 公开参照基线 |

### 短并发（L=512）与长上下文（L=128K）单请求状态对比

回到第 1 节的两种典型在线场景：**短请求高并发（$L = 512$）** vs **长上下文 Agent（$L = 128\text{K}$）**，直接对比单条请求需要占用的历史状态显存/持久化体积：

| 模型 / 参照基线 | $L = 512$（短请求高并发） | $L = 128\text{K}$（长上下文 Agent） | 容量主导项与工程特征 |
|---|---|---|---|
| **32 层标准 GQA-8（BF16）** | 64 MiB | **16.00 GiB** | 纯线性增长，128K 单请求就吃满大半张卡 |
| **32 层标准 GQA-8（FP8）** | 32 MiB | **8.00 GiB** | 精度减半，仍受限于线性系数 |
| **Qwen3.8-2.4T**（69 GDN BF16 + 23 Full FP8） | **307 MiB**（284 固定 + 23 KV） | **6.03 GiB**（284 MiB + 5.75 GiB） | 短请求被 284 MiB 固定状态拉高近 10 倍；长序列靠 75% GDN 省显存 |
| **DeepSeek-V4.1-Flash**（FP4 Global KV + SWA） | **~0.43 MiB** Global KV（+ 1.35 MiB 短驻 SWA） | **~111 MiB** Global KV（+ 1.35 MiB 短驻 SWA） | 短长序列均极轻；靠 CED + CSA2 + FP4 压低斜率，SWA 不落持久盘 |
| **GLM-5.3-Flash**（34 KDA + 11 Sparse MLA） | 受 34 层 KDA 固定 `State Pool` 主导 | 固定 KDA State + 11 层低秩 MLA（线性项远低于 Qwen3.8 的 23 层 Full GQA） | 折中路线：短并发仍需盯 `State Pool`，超长上下文线性增长更平缓 |

---

## 7. 推理引擎如何管理多类型缓存

对比 Qwen3.8、GLM-5.3-Flash 和 DeepSeek-V4.1 可以看到，**Attention 的存储压缩已经同时沿四个维度相乘：Head/Feature 维（GQA/MLA）、Token 维（DSA/QSA）、Layer 维（CED/CSA2）以及 Precision 维（FP8/FP4）**。

![图 12｜缓存压缩的四个维度：Head × Token × Layer × Precision](/assets/img/posts/llm-architecture-2026/fig16-axes.svg)

过去推理引擎“所有层共用一套等长 `Page Table` 管理连续 KV Tensor”的假设已经失效。新一代 Runtime（vLLM / SGLang / DeepInfer / Mooncake）需要按统一的版本标识、布局 ABI 和对齐 Token 边界，同时管好五类生命周期完全不同的状态：

![图 13｜多类型推理 State：生命周期、存储层与 P/D Transfer](/assets/img/posts/llm-architecture-2026/fig15-runtime.svg)

长上下文请求恢复或跨节点迁移时，调度器的核心决策是在**跨存储搬运恢复（索引查找、排队、RDMA/H2D 传输与挂载）**和**本地重算重放（按缺失长度重新 Prefill 或增量 Replay）**之间做耗时权衡。落到真实推理引擎实现上，四类状态对应四种不同的存储和恢复策略：

1. **全局压缩 KV（MLA Latent / FP4 Global KV）**：单 Token 字节数极小、重算成本高，且支持按页哈希去重，适合放入 L2 Host 与 L3 RDMA / SSD 持久池长期缓存。例如 [SGLang HiCache](/posts/sglang-hicache/#ch10) 对 MLA 只由 Rank 0 备份一份，[DeepInfer](/posts/deepinfer-ascend/#ch4) 则把 128-Token 分页 Block KV 持久化到 3FS 专用 SSD 集群。
2. **循环状态（GDN / KDA Recurrent State + Conv State）**：单次快照体积大（Qwen3.8 为 284 MiB/请求），且不支持任意 Token 切片，需要在推理引擎里单独划分 `State Pool`，并在工具调用边界等关键位置做稀疏 Checkpoint，恢复时通过 Checkpoint + 尾部 Chunkwise 增量重放（如 SGLang 的 ReplaySSM）对齐到最新位置。
3. **局部滑动窗口（SWA State）与派生索引（Reuse Top-K）**：重建窗口有界且计算开销恒定，适合只在 GPU / 本机 Host DRAM 短驻，淘汰后直接通过 Bounded Replay 按需重建，不占远端持久盘和跨机带宽（如 DeepInfer 把 1.35 MiB 的前 20 层 SWA 留在本机 Host 内存、通过 400G VLAN 回拉，Miss 时只重放 128 个 Token，同时需注意 YOCO 截断带来的 `L − 134` 命中上界，详见 [DeepInfer 第 6 节](/posts/deepinfer-ascend/#ch6)）。
4. **外部词组查找表（Engram / N-gram Embedding）**：属于跨请求共享的只读模型参数，与请求私有状态完全解耦，常驻 Host DRAM 并按输入 Token 哈希经 PCIe 或单边 RDMA 异步预取到 GPU。

---

## 参考资料

1. [Qwen3.8-2.4T-A95B 官方 Model Card 与结构配置](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [Qwen3.8 GitHub](https://github.com/QwenLM/Qwen3.8)
2. Qiu et al., [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320), 2026（§2.1 GDN、§2.2 QSA、§2.3 Gated Residual & N-gram Embedding）
3. vLLM Team, [PD Serving of Qwen3.8-2.4T](https://vllm-project.github.io/2026/09/21/qwen38-pd-serving.html), 2026
4. Z.ai, [GLM-5.3: Frontier Coding with Emergent Cyber Capabilities](https://z.ai/blog/glm-5.3) · [GLM-5.3-Flash: Frontier Intelligence, Flash Cost](https://z.ai/blog/glm-5.3-flash), 2026
5. [GLM-5.3-Flash 官方 config.json](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [SGLang GLM-5.3-Flash 部署指南](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)
6. DeepSeek-AI, [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969), 2026（§2.2 CED、§2.3 CSA2、§3.2 Bounded Replay）
7. [DeepSeek-V4.1-Flash 官方 Model Card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
8. OpenAI, [gpt-oss Model Card](https://deploymentsafety.openai.com/gpt-oss) · [GPT-6 and Intelligent UI for everyone](https://openai.com/index/gpt-6-for-everyone/), 2026
9. Anthropic, [Introducing Claude Opus 5.5](https://www.anthropic.com/claude-opus-5-5), 2026
10. [SGLang HiCache 解析](/posts/sglang-hicache/)
11. [DeepSeek DeepInfer 与国产算力适配](/posts/deepinfer-ascend/)
